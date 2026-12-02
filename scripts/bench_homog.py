import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tomas import supershape as ss
from tomas.homogenizer import FastFluidHomogenizer, homogenize_batch_parallel

if __name__ == "__main__":
    fish = ss.SuperShapes.from_6params(np.array([[0.7158, 0.3757, 0.6039, 1.4787, 0.4349, 0.5857]]))
    polys, _ = ss.super_shape_to_shapely_polygon(fish, prune_out_intersecting_shapes=False)
    dens = ss.project_shapely_polygons_to_density(polys, 150, 150, True)

    for mt in [11, -2]:
        t0 = time.time()
        hom = FastFluidHomogenizer(150, 150, mtype=mt)
        t1 = time.time()
        ch1 = hom.homogenize(dens[0])
        t2 = time.time()
        ch2 = hom.homogenize(dens[0])
        t3 = time.time()
        hom.close()
        print(f"mtype={mt:2d}: init={t1-t0:.2f}s, solve1={t2-t1:.3f}s, solve2={t3-t2:.3f}s, "
              f"C00={ch2[0,0]:.12e}, C11={ch2[1,1]:.12e}")

    ext = ss.default_shape_extents()
    shapes = ss.generate_random_super_shapes(120, ext, seed=27)
    polys, _ = ss.super_shape_to_shapely_polygon(shapes, prune_out_intersecting_shapes=True)
    imgs = ss.project_shapely_polygons_to_density(polys, 150, 150, True)

    t0 = time.time()
    c00, c11, c01, c10 = homogenize_batch_parallel(
        imgs, 150, 150, num_workers=12, threads_per_worker=2, mtype=-2, chunk_size=10
    )
    dt = time.time() - t0
    print(f"Parallel 120 shapes (12 workers, mtype=-2): {dt:.2f}s "
          f"({dt/120:.4f}s/shape -> 7000 shapes ~ {dt/120*7000/60:.2f} min)")
    print(f"  c00 range: [{c00.min():.4e}, {c00.max():.4e}], c11 range: [{c11.min():.4e}, {c11.max():.4e}]")
