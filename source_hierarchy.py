import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_labels(labels, n_parent, n_child):
    labels = np.asarray(labels)
    if labels.shape != (n_child,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("invalid hierarchy parent array")
    if not np.array_equal(np.unique(labels), np.arange(n_parent)):
        raise ValueError("hierarchy must have contiguous nonempty parent nodes")


def _cluster(coords, hemi, adjacency, per_hemi):
    labels = np.full(len(coords), -1, dtype=np.int64)
    for side in (0, 1):
        ids = np.flatnonzero(hemi == side)
        graph = adjacency[ids][:, ids].tocsr()
        if connected_components(graph, directed=False)[0] != 1:
            raise ValueError(f"hemisphere {side} graph is disconnected")
        model = AgglomerativeClustering(
            n_clusters=per_hemi, connectivity=graph, linkage="ward"
        )
        local = model.fit_predict(coords[ids])
        labels[ids] = local + side * per_hemi
    _check_labels(labels, 2 * per_hemi, len(coords))
    for parent in range(2 * per_hemi):
        ids = np.flatnonzero(labels == parent)
        if connected_components(adjacency[ids][:, ids], directed=False)[0] != 1:
            raise ValueError(f"cluster {parent} is not graph-connected")
    return labels


def _pool_geometry(coords, area, labels, n_parent):
    weight = np.bincount(labels, weights=area, minlength=n_parent)
    centers = np.stack(
        [
            np.bincount(labels, weights=area * coords[:, i], minlength=n_parent)
            / weight
            for i in range(3)
        ],
        axis=1,
    )
    return (centers, weight)


def build(head, dataset):
    head = Path(head)
    dataset = Path(dataset)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "finished" or sha(head) != manifest["head_sha256"]:
        raise ValueError("head does not match finished dataset manifest")
    with np.load(head, allow_pickle=False) as z:
        xyz = z["positions_m"].astype(np.float64)
        hemi = z["hemispheres"].astype(np.int64)
        area = z["area_m2"].astype(np.float64)
        rows = z["graph_row"]
        cols = z["graph_col"]
        names = z["channel_names"].copy()
        vertices = z["source_surface_vertex"].copy()
    with np.load(dataset / "geometry.npz", allow_pickle=False) as z:
        if not (
            np.array_equal(z["channel_names"], names)
            and np.array_equal(z["hemispheres"], hemi)
            and np.array_equal(z["source_surface_vertex"], vertices)
            and np.allclose(z["positions_m"], xyz, rtol=0, atol=1e-10)
            and np.allclose(z["area_m2"], area, rtol=0, atol=1e-12)
        ):
            raise ValueError(
                "dataset source/electrode order or geometry differs from head"
            )
    if (
        xyz.shape != (1024, 3)
        or area.shape != (1024,)
        or (not np.isfinite(xyz).all())
        or (not np.isfinite(area).all())
        or np.any(area <= 0)
    ):
        raise ValueError(
            "expected finite positions and positive areas for 1024 sources"
        )
    if (
        not np.array_equal(np.unique(hemi), [0, 1])
        or len(names) != 64
        or np.any(hemi[rows] != hemi[cols])
    ):
        raise ValueError("unexpected hemispheres, channels, or cross-hemisphere edges")
    adj = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(1024, 1024))
    adj = (adj + adj.T > 0).astype(np.float64).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    fine_to_mid = _cluster(xyz, hemi, adj, 128)
    xyz256, area256 = _pool_geometry(xyz, area, fine_to_mid, 256)
    hemi256 = np.repeat(np.arange(2), 128)
    adj256 = csr_matrix(
        (np.ones(len(rows)), (fine_to_mid[rows], fine_to_mid[cols])), shape=(256, 256)
    )
    adj256 = (adj256 + adj256.T > 0).astype(np.float64).tocsr()
    adj256.setdiag(0)
    adj256.eliminate_zeros()
    mid_to_coarse = _cluster(xyz256, hemi256, adj256, 32)
    xyz64, area64 = _pool_geometry(xyz256, area256, mid_to_coarse, 64)
    result = dict(
        parent1024to256=fine_to_mid,
        parent256to64=mid_to_coarse,
        xyz1024=xyz.astype(np.float32),
        xyz256=xyz256.astype(np.float32),
        xyz64=xyz64.astype(np.float32),
        area1024=area.astype(np.float32),
        area256=area256.astype(np.float32),
        area64=area64.astype(np.float32),
    )
    meta = {
        "head_sha256": sha(head),
        "dataset_manifest_sha256": sha(dataset / "manifest.json"),
        "geometry_sha256": sha(dataset / "geometry.npz"),
        "method": "hemisphere-separated connected Ward clustering",
        "scales": [64, 256, 1024],
        "source_pooling": "area-weighted average",
        "units": "coordinates in meters",
        "electrode_order": names.tolist(),
    }
    return (result, meta)


def load_hierarchy(path, dataset):
    dataset = Path(dataset)
    with np.load(path, allow_pickle=False) as z:
        result = {key: z[key].copy() for key in z.files if key != "metadata_json"}
        meta = json.loads(str(z["metadata_json"]))
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if (
        meta["dataset_manifest_sha256"] != sha(dataset / "manifest.json")
        or meta["geometry_sha256"] != sha(dataset / "geometry.npz")
        or meta["head_sha256"] != manifest["head_sha256"]
    ):
        raise ValueError("hierarchy metadata does not match dataset")
    _check_labels(result["parent1024to256"], 256, 1024)
    _check_labels(result["parent256to64"], 64, 256)
    return (result, meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    hierarchy, meta = build(a.head, a.dataset)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("xb") as f:
        np.savez_compressed(f, **hierarchy, metadata_json=json.dumps(meta))
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
