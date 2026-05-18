import argparse
import uvicorn

from sim.server import create_app


def main():
    parser = argparse.ArgumentParser(description="Robot Sim — web interface")
    parser.add_argument("--agent", choices=["keyboard", "ppo"], default="keyboard")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to PPO checkpoint. Default: model/ppo_best/best_model")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app(agent=args.agent, checkpoint=args.checkpoint)
    print(f"Open http://localhost:{args.port} in your browser")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
