"""Run a so101-walk policy on a real SO-101 follower arm.

Uses the standard LeRobot calibration (lerobot-calibrate --robot.type=so101_follower --robot.id=follower).
    python deploy/deploy.py --hold        # ease into the start pose and hold
    python deploy/deploy.py --seconds 8   # walk

Torque is disabled on every exit path (Ctrl-C, exception, temperature abort).
"""
import argparse, json, os, sys, time
import numpy as np, torch, scservo_sdk as scs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from so101walk.env import Q0, ACT_SCALE
from so101walk.policy import ActorCritic, RunningNorm

IDS = [1, 2, 3, 4, 5, 6]          # pan, lift, elbow, wrist flex, wrist roll, gripper
RAD_PER_COUNT = 2 * np.pi / 4096
CAL_DIR = os.path.expanduser("~/.cache/huggingface/lerobot/calibration/robots/so_follower")
JLO = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, -0.17])
JHI = np.array([1.92, 1.75, 1.69, 1.66, 2.84, 1.75])
ADDR_TORQUE_EN, ADDR_GOAL, ADDR_TORQUE_LIM, ADDR_POS, ADDR_VOLT, ADDR_TEMP = 40, 42, 48, 56, 62, 63

ap = argparse.ArgumentParser()
ap.add_argument("--robot_id", default="follower", help="id used with lerobot-calibrate")
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--ckpt", default="checkpoints/walk.pt")
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--cap", type=int, default=350, help="servo torque limit, 0-1000 (350 = 35%%)")
ap.add_argument("--hz", type=float, default=40.0)
ap.add_argument("--max_temp", type=int, default=55)
ap.add_argument("--hold", action="store_true", help="ease into the start pose and hold, no policy")
args = ap.parse_args()

# LeRobot calibration: the servo homing offsets put LeRobot's middle pose (the sim zero pose) at
# count 2047. The gripper's closed end, range_min, is sim zero.
cal = json.load(open(os.path.join(CAL_DIR, f"{args.robot_id}.json")))
C0 = np.array([2047.0] * 5 + [cal["gripper"]["range_min"]])
q_of = lambda c: (c - C0) * RAD_PER_COUNT
c_of = lambda q: np.clip(np.round(C0 + q / RAD_PER_COUNT), 0, 4095).astype(int)

port = scs.PortHandler(args.port); pk = scs.PacketHandler(0)
assert port.openPort() and port.setBaudRate(1_000_000), f"cannot open {args.port}"
r1 = lambda i, a: pk.read1ByteTxRx(port, i, a)[0]
counts = lambda: np.array([pk.read2ByteTxRx(port, i, ADDR_POS)[0] for i in IDS], float)
def send(q):
    for i, c in zip(IDS, c_of(q)):
        pk.write2ByteTxRx(port, i, ADDR_GOAL, int(c))
def torque(on):
    for i in IDS:
        pk.write1ByteTxRx(port, i, ADDR_TORQUE_EN, int(on))

ck = torch.load(os.path.join(ROOT, args.ckpt), map_location="cpu", weights_only=False)
od = ck["model"]["pi.0.weight"].shape[1]
ac = ActorCritic(od, 6); ac.load_state_dict(ck["model"]); ac.eval()
norm = RunningNorm(od); norm.load(ck["obs_norm"]); kw = ck["env_kw"]
dt, q0 = 1.0 / args.hz, Q0["upright"]
fhz = kw.get("act_filter_hz", 0.0)
alpha = 1 - np.exp(-2 * np.pi * fhz * dt) if fhz > 0 else 1.0
MAX_RATE = 0.12  # rad per control step, as in training
log = []
try:
    print("temps", [r1(i, ADDR_TEMP) for i in IDS], "V", r1(1, ADDR_VOLT) / 10)
    q = q_of(counts())
    for i in IDS:
        pk.write2ByteTxRx(port, i, ADDR_TORQUE_LIM, args.cap)
    send(q); torque(True)
    n = int(3 * args.hz)
    for k in range(n):  # ease into the start pose over 3 s
        send(q + (q0 - q) * (k + 1) / n); time.sleep(dt)
    time.sleep(1.0)
    if args.hold:
        print("holding start pose, q =", np.round(q_of(counts()), 2).tolist()); time.sleep(2.0)
        raise SystemExit
    q = q_of(counts()); prev_q = q.copy(); prev_a = np.zeros(6); filt = q0.copy(); target = q0.copy()
    t0 = time.time()
    for t in range(int(args.seconds * args.hz)):
        tk = time.time()
        q = q_of(counts()); qd = (q - prev_q) / dt
        ph = 2 * np.pi * kw.get("phase_hz", 1.0) * t * dt
        parts = [q - q0, prev_q - q0, 0.1 * qd, prev_a, [np.sin(ph), np.cos(ph)]]
        if fhz > 0:
            parts.append(filt - q0)
        obs = np.concatenate(parts).astype(np.float32); prev_q = q
        with torch.no_grad():
            a = np.clip(ac.pi(torch.as_tensor(norm(obs[None]))).numpy()[0], -1, 1)
        des = np.clip(q0 + ACT_SCALE * a, JLO, JHI)
        filt = filt + alpha * (des - filt)
        target = target + np.clip(filt - target, -MAX_RATE, MAX_RATE)
        send(target); prev_a = a
        log.append(dict(t=tk - t0, q=q.tolist(), a=a.tolist(), target=target.tolist()))
        if t % 20 == 0 and max(r1(i, ADDR_TEMP) for i in IDS) > args.max_temp:
            print("temperature abort"); break
        time.sleep(max(0.0, dt - (time.time() - tk)))
    print(f"ran {len(log)} steps in {time.time() - t0:.2f}s")
finally:
    torque(False)
    for i in IDS:
        pk.write2ByteTxRx(port, i, ADDR_TORQUE_LIM, 1000)
    print("torque off")
    if log:
        os.makedirs(os.path.join(ROOT, "deploy", "logs"), exist_ok=True)
        json.dump(log, open(os.path.join(ROOT, "deploy", "logs", f"run_{int(time.time())}.json"), "w"))
    port.closePort()
