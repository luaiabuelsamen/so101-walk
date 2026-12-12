# so101-walk

An SO-101 arm that walks: the base is the back foot, the gripper the front foot. PPO in MuJoCo, then run on the real arm with no fine-tuning.

![sim](media/sim.gif)

Real arm: https://x.com/luailol/status/2131449437964882004

![loop](media/fig_loop.png)

PPO reward per step, with heading $\psi$ and joint torques $\tau$:

$$r_t = \Delta x - w_\psi \dot\psi^2 - w_y |\Delta y| - w_a \lVert a_t - a_{t-1} \rVert^2 - w_\tau \lVert \tau \rVert^2 - w_q\,(\text{near joint limits})$$

The episode ends with a penalty if the base tips over. Heading and sideways drift come from sim state the policy never observes, so the real arm needs only its joint angles.

In sim, the policy covers 132 ± 20 cm per 10 s with no falls over 128 randomized episodes.

## Sim

```bash
pip install -r requirements.txt
./scripts/fetch_menagerie.sh
python eval.py checkpoints/walk.pt --episodes 32
```

Train (two stages, about 1.5 h on a Jetson Orin):

```bash
python train.py --name I --torque 1.0 --flip_up 0.7 --w_yaw 0.5 --w_lat 50 --act_filter_hz 3 \
  --workers 4 --envs_per_worker 64 --total_steps 15e6
python train.py --name K --resume runs/I/best.pt --torque 1.0 --flip_up 0.7 --w_yaw 0.5 --w_lat 50 \
  --act_filter_hz 3 --workers 4 --envs_per_worker 64 --lr 1e-4 --w_rate 0.3 --total_steps 8e6
```

## Real arm

SO-101 follower, 12 V. Calibrate once with LeRobot, then:

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=follower
python deploy/deploy.py --hold        # ease into the start pose and hold
python deploy/deploy.py --seconds 8   # walk
```

Torque is capped at 35% and switched off on any exit or above 55 °C. Give the cables slack: taut cables hold the base in place.

Robot model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), hardware by [The Robot Studio](https://github.com/TheRobotStudio/SO-ARM100). MIT.
