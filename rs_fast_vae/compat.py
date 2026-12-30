"""Runtime checks for optional CUDA kernels. Keep the portable path free of CUDA imports."""

import hashlib
import inspect
import io
import textwrap
import tokenize

import torch

TORCH_VERSION = "2.14.0+cu130"
TRITON_VERSION = "3.8.0"
CUDNN_VERSION = 92400


def _method_digest(src):
    ignore = {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}
    tokens = tokenize.generate_tokens(io.StringIO(textwrap.dedent(src)).readline)
    body = [
        t.string if t.type != tokenize.INDENT else "<INDENT>"
        for t in tokens
        if t.type not in ignore
    ]
    return hashlib.sha256(repr(body).encode()).hexdigest()


def method_matches(fn, expected):
    # inspect.getsource follows __wrapped__, which would hide replacement behavior.
    if not inspect.isfunction(fn) or hasattr(fn, "__wrapped__"):
        return False
    try:
        return _method_digest(inspect.getsource(fn)) == expected
    except (OSError, TypeError, ValueError, SyntaxError, tokenize.TokenError):
        return False


class ContextUnavailable(RuntimeError):
    """No stable CUDA context identity is available for this dispatch."""


def current_context():
    """Return the handle for driver calls and its lifetime ID for all cache keys."""
    try:
        from cuda.bindings import driver

        err, ctx = driver.cuCtxGetCurrent()
        if err or not ctx or not int(ctx):
            raise ContextUnavailable("No active CUDA context")
        err, uid = driver.cuCtxGetId(ctx)
        if err:
            raise ContextUnavailable(f"cuCtxGetId failed ({err})")
        return ctx, int(uid)
    except ContextUnavailable:
        raise
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ContextUnavailable("Unable to identify CUDA context") from exc


def current_stream_supported(device):
    return (
        torch.cuda.current_device() == device.index and not torch.cuda.is_current_stream_capturing()
    )


def cudnn_abi():
    return torch.backends.cudnn.enabled and torch.backends.cudnn.version() == CUDNN_VERSION


def default_conv_policy():
    return (
        not torch.backends.cudnn.benchmark
        and not torch.backends.cudnn.deterministic
        and not torch.are_deterministic_algorithms_enabled()
    )


def supports_conv(triton=None):
    """Check the libraries and policy that determine convolution reduction order."""
    return (
        torch.__version__ == TORCH_VERSION
        and (triton is None or triton.__version__ == TRITON_VERSION)
        and cudnn_abi()
        and default_conv_policy()
    )
