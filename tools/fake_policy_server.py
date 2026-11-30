"""A LeRobot async policy server with no model: every observation gets a chunk of "hold the observed joints".

Each action also carries a non-zero base_v/base_w, so a run proves the client parks the base anyway.
It skips LeRobot's raw_observation_to_observation and the checkpoint's preprocessor, so it CANNOT catch a
wrong camera name, image size or normalisation: only a real server with a real checkpoint does.

    uv run --no-project --python 3.10 --with "lerobot[async]==0.4.4" python -m tools.fake_policy_server --port 8080
"""

import argparse
import os
import pickle  # nosec: same trust model as LeRobot's own server, local use only
import signal
from concurrent import futures

from teleop.policy import OBS_KEYS

BASE = (0.2, 0.5)  # m/s, rad/s: non-zero on purpose, the client must still send (0, 0)


def interrupt(*_) -> None:
    raise KeyboardInterrupt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    # LeRobot's async classes create logs/ in the cwd when imported: keep it under data/.
    os.makedirs("data/async", exist_ok=True)
    os.chdir("data/async")
    import grpc
    import torch
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.policy_server import PolicyServer
    from lerobot.transport import services_pb2, services_pb2_grpc

    class HoldServer(PolicyServer):
        """LeRobot's server (handshake, observation queue, chunk timing) minus the model."""

        def SendPolicyInstructions(self, request, context):  # noqa: N802
            specs = pickle.loads(request.data)  # nosec
            self.lerobot_features, self.actions_per_chunk = specs.lerobot_features, specs.actions_per_chunk
            self.logger.info(f"no model loaded; answering with base_v, base_w = {BASE}")
            return services_pb2.Empty()

        def _predict_action_chunk(self, obs):
            raw = obs.get_observation()
            hold = torch.tensor([raw[k] for k in OBS_KEYS] + list(BASE))
            self.last_processed_obs = obs
            return self._time_action_chunk(obs.get_timestamp(), [hold] * self.actions_per_chunk, obs.get_timestep())

    for sig in (signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            signal.signal(sig, interrupt)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(
        HoldServer(PolicyServerConfig(host=args.host, port=args.port, fps=args.fps)), server
    )
    server.add_insecure_port(f"{args.host}:{args.port}")
    server.start()
    print(f"fake policy server on {args.host}:{args.port}", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop(0)
        print("fake policy server stopped", flush=True)


if __name__ == "__main__":
    main()
