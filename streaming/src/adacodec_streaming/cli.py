"""Command-line entry points; --help and check-env do not load a model."""
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="adacodec-streaming")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-env", help="Report the installed serving dependency versions")
    serve = commands.add_parser("serve", help="Start a single-GPU JSON chat service")
    serve.add_argument("--model", required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--served-model-name", default="adacodec-streaming")
    serve.add_argument("--cache-patch", choices=("on", "off"), default="on")
    serve.add_argument("--max-model-len", type=int, default=16384)
    serve.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    serve.add_argument("--mm-cache-gb", type=float, default=1.0)
    serve.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture for debugging")
    serve.add_argument("--max-sessions", type=int, default=8)
    serve.add_argument("--max-frames", type=int, default=128)
    serve.add_argument("--fps", type=float, default=4.0)
    serve.add_argument("--residual-jpeg-quality", type=int, default=0)
    serve.add_argument("--me-backend", choices=("auto", "cpp", "torch"), default="auto")
    serve.add_argument("--me-device", default="cpu")
    serve.add_argument("--me-workers", type=int, default=8)
    serve.add_argument("--me-cache-size", type=int, default=32)
    args = parser.parse_args(argv)
    if args.command == "check-env":
        from .compatibility import REFERENCE_VERSIONS, installed_versions, matches_version
        installed = installed_versions()
        compatible = all(matches_version(installed[name], version) for name, version in REFERENCE_VERSIONS.items())
        print(json.dumps({"reference": REFERENCE_VERSIONS, "installed": installed, "compatible": compatible}, indent=2))
        return 0 if compatible else 2
    if not 1 <= args.port <= 65535:
        parser.error("port must be in [1,65535]")
    import uvicorn
    from .server import Settings, create_app
    settings = Settings(**{key: value for key, value in vars(args).items() if key not in ("command", "host", "port")})
    uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1)
    return 0
