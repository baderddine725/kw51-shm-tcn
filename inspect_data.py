import sys, glob
import scipy.io, h5py

for path in glob.glob("data/**/*.mat", recursive=True):
    print(f"\n=== {path}")
    try:                                   # older MATLAB format
        mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
        for k, v in mat.items():
            if not k.startswith("__"):
                print(f"{k:20s} {type(v).__name__:12s} {getattr(v, 'shape', '')}")
                if hasattr(v, "_fieldnames"):        # MATLAB struct
                    for f in v._fieldnames:
                        print(f"   .{f:16s} {getattr(getattr(v, f), 'shape', '')}")
    except NotImplementedError:            # v7.3 = HDF5
        with h5py.File(path, "r") as h:
            h.visititems(lambda n, o: print(n, getattr(o, "shape", "")))