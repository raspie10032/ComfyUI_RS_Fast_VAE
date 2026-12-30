"""Subset of cudnn_graph_v9.h (cuDNN 9.24) used for convolution queries."""

import ctypes as ct
from enum import IntEnum


class Desc(IntEnum):
    CONVOLUTION = 1
    ENGINE = 2
    ENGINECFG = 3
    ENGINEHEUR = 4
    KNOB_CHOICE = 7
    OPERATION_CONVOLUTION_FORWARD = 10
    OPERATIONGRAPH = 15
    TENSOR = 17


class Attr(IntEnum):
    CONVOLUTION_COMP_TYPE = 100
    CONVOLUTION_CONV_MODE = 101
    CONVOLUTION_DILATIONS = 102
    CONVOLUTION_FILTER_STRIDES = 103
    CONVOLUTION_POST_PADDINGS = 104
    CONVOLUTION_PRE_PADDINGS = 105
    CONVOLUTION_SPATIAL_DIMS = 106
    ENGINEHEUR_MODE = 200
    ENGINEHEUR_OPERATION_GRAPH = 201
    ENGINEHEUR_RESULTS = 202
    ENGINECFG_ENGINE = 300
    ENGINECFG_KNOB_CHOICES = 302
    KNOB_CHOICE_KNOB_TYPE = 600
    KNOB_CHOICE_KNOB_VALUE = 601
    OPERATION_CONVOLUTION_FORWARD_ALPHA = 700
    OPERATION_CONVOLUTION_FORWARD_BETA = 701
    OPERATION_CONVOLUTION_FORWARD_CONV_DESC = 702
    OPERATION_CONVOLUTION_FORWARD_W = 703
    OPERATION_CONVOLUTION_FORWARD_X = 704
    OPERATION_CONVOLUTION_FORWARD_Y = 705
    OPERATIONGRAPH_HANDLE = 800
    OPERATIONGRAPH_OPS = 801
    TENSOR_BYTE_ALIGNMENT = 900
    TENSOR_DATA_TYPE = 901
    TENSOR_DIMENSIONS = 902
    TENSOR_STRIDES = 903
    TENSOR_UNIQUE_ID = 906
    ENGINE_GLOBAL_INDEX = 1301


class Type(IntEnum):
    HANDLE = 0
    DATA_TYPE = 1
    INT64 = 3
    FLOAT = 4
    CONVOLUTION_MODE = 7
    HEUR_MODE = 8
    KNOB_TYPE = 9
    BACKEND_DESCRIPTOR = 15


class Knob(IntEnum):
    TILE_SIZE = 2
    USE_TEX = 3
    KBLOCK = 5
    SPLIT_K_BUF = 12
    TILEK = 13
    STAGES = 14
    REDUCTION_MODE = 15
    SPLIT_K_SLC = 17
    IDX_MODE = 18
    SPECFILT = 23


DATA_FLOAT = 0
DATA_BFLOAT16 = 9
CROSS_CORRELATION = 1
HEUR_MODE_INSTANT = 0

STORAGE = {
    Type.HANDLE: ct.c_void_p,
    Type.DATA_TYPE: ct.c_int,
    Type.INT64: ct.c_int64,
    Type.FLOAT: ct.c_float,
    Type.CONVOLUTION_MODE: ct.c_int,
    Type.HEUR_MODE: ct.c_int,
    Type.KNOB_TYPE: ct.c_int,
    Type.BACKEND_DESCRIPTOR: ct.c_void_p,
}


def bind(lib):
    """Specify every signature before the first call, including size_t on 64-bit hosts."""
    ptr, enum, count = ct.c_void_p, ct.c_int, ct.c_int64
    lib.cudnnGetVersion.argtypes = ()
    lib.cudnnGetVersion.restype = ct.c_size_t
    for fn, args in (
        (lib.cudnnCreate, (ct.POINTER(ptr),)),
        (lib.cudnnDestroy, (ptr,)),
        (lib.cudnnBackendCreateDescriptor, (enum, ct.POINTER(ptr))),
        (lib.cudnnBackendDestroyDescriptor, (ptr,)),
        (lib.cudnnBackendFinalize, (ptr,)),
        (lib.cudnnBackendSetAttribute, (ptr, enum, enum, count, ptr)),
        (lib.cudnnBackendGetAttribute, (ptr, enum, enum, count, ct.POINTER(count), ptr)),
    ):
        fn.argtypes = args
        fn.restype = ct.c_int
