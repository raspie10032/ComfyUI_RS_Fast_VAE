"""Exercise actual CUDA context lifetimes in an isolated process without a GPU reset."""

from cuda.bindings import driver

from rs_fast_vae import compat, norm
from rs_fast_vae.wan import aot, attention


def checked(result):
    if result[0]:
        raise RuntimeError(result[0])
    if len(result) > 1:
        return result[1]


def check(index):
    dev = checked(driver.cuDeviceGet(index))
    attr = driver.CUdevice_attribute
    major = checked(
        driver.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
    )
    minor = checked(
        driver.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
    )
    sm = major * 10 + minor
    if sm not in (89, 120):
        print(f"GPU {index} sm{sm} skipped (no included kernel pack)")
        return False

    key = next(k for k, v in aot._manifest(sm).items() if v["name"] == "_norm_act")
    caches = (norm._load, norm._pointwise, attention._build, aot._module)
    misses = [fn.cache_info().misses for fn in caches]
    ids, addresses = set(), set()
    for _ in range(3):
        # No PyTorch allocations in the private context. Only destroy the context we created.
        ctx = checked(driver.cuCtxCreate(None, 0, dev))
        try:
            cur, uid = compat.current_context()
            if int(cur) != int(ctx) or uid in ids:
                raise RuntimeError("Wrong active context or repeated context ID")
            ids.add(uid)
            addresses.add(int(cur))
            for _ in range(2):
                functions = (
                    norm._load(uid, sm)[1],
                    norm._pointwise(uid, sm, "wide_norm"),
                    attention._build(uid, sm)[1],
                    aot._module(uid, sm, key)[1],
                )
                for fn in functions:
                    checked(
                        driver.cuFuncGetAttribute(
                            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fn
                        )
                    )
        finally:
            checked(driver.cuCtxDestroy(ctx))

    loads = [fn.cache_info().misses - m for fn, m in zip(caches, misses, strict=True)]
    print(f"GPU {index} sm{sm}  IDs={len(ids)}  addresses={len(addresses)}  loads={loads}")
    if loads != [len(ids)] * len(caches):
        raise RuntimeError("Expected one load per kernel and context lifetime")
    return True


if __name__ == "__main__":
    checked(driver.cuInit(0))
    if not sum(check(i) for i in range(checked(driver.cuDeviceGetCount()))):
        raise SystemExit("No supported CUDA device visible")
