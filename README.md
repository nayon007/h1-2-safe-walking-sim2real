# Stable and safe walking for a full-size humanoid, from simulation to hardware

Reinforcement-learning locomotion for a 27-DoF, 67 kg humanoid (Unitree H1-2), aimed at spaces shared with people:
it has to start walking from rest, stay stable under motor effects the training simulator does not model, keep its
own limbs and joints within safe bounds, and steer around obstacles and pedestrians with its own head sensors.

This repository is an overview of the work, with selected results and short code excerpts. The full training and
deployment code is not public yet.

<p>
<img src="results/media/isaac_walk.gif" width="32%" alt="Policy in Isaac Lab">
<img src="results/media/mujoco_gate_walk_0.8ms.gif" width="32%" alt="Same policy in MuJoCo with the robot controller">
<img src="results/media/navigation_with_people.gif" width="32%" alt="Navigation among simulated pedestrians in MuJoCo">
</p>

*Left: walking policy in Isaac Lab, where it is trained. Middle: the same policy in MuJoCo, run by the real robot's
controller code at 0.8 m/s. Right: navigation with six simulated pedestrians in MuJoCo, using the rendered depth
camera and lidar.*

## The question

Training curves in one simulator say little about what a policy will do on the robot. Our first deployable policy
walked well in its training simulator, but on the real robot it stood calmly and never took a step. Later, a policy
with the best training curves so far turned out to drive its legs in a 25 Hz bang-bang pattern. So the central
question of this work is:

> **Can a second simulator, running the robot's own controller with joint friction and actuator latency, predict
> hardware behaviour better than training metrics, and catch unsafe behaviour before it reaches the robot?**

## Approach

```mermaid
flowchart LR
    A["Isaac Lab<br/>PPO, 4096 robots<br/>terrain curriculum"] -->|export| B["Validation gate (MuJoCo)<br/>robot controller code<br/>friction, latency, spectrum,<br/>self-collision, joint limits"]
    B -->|pass| C["Real robot<br/>same controller code<br/>safety gantry first"]
    B -.->|fail: change the training recipe| A
    C -.->|logs: compare with the gate| B
```

1. **Walking policy** (50 Hz, IMU and joint encoders only): gait clock, contact-pattern reward, heading-error input,
   left-right symmetry loss, smoothness terms (action rate, jerk, Lipschitz penalty), and randomized friction,
   masses, gains and 0-10 ms actuator delay.
2. **Whole-body safety terms.** The robot's URDF collision shapes are placeholders, so a policy can push its hands
   into its hips at no cost. We fit a capsule to each link's mesh and penalize self-collision (3 cm clearance band)
   and joint speed or torque above 80 % of the motor limit.
3. **Validation gate.** Every policy runs in MuJoCo through the same controller code as on the robot: stand up from a
   gantry, stand still, walk at 0.2 / 0.4 / 0.8 m/s with 0-5 Nm of joint friction, pushes, and a spectral chatter test
   at 2 ms latency. Only policies that pass go on hardware.
4. **Navigation among people** (10 Hz): a CNN policy on a map fused from the head depth camera (RealSense D435i) and
   lidar (Livox MID-360), trained with pedestrians that follow a social force model, plus a swept-disc safety stop.
5. **Optional gait prior.** A leg-motion reward from the mean gait cycle of a small public motion-capture dataset
   (131 walking cycles), used as a style term and as a stress test for the safety terms.

## Results so far

### On hardware

<img src="results/hardware_trial8.png" width="100%" alt="Stepping on the real robot">

*A gait-clock policy stepping on the real robot, frames 1.6 s apart. The robot hangs from a safety gantry and an
operator steadies the torso.*

![Hardware logs](results/deploy.png)

*From the robot's own logs. (a) The first policy settles into a crouch and never steps (six trials). (b) With a gait
clock the robot steps on command. (c) A later policy ran 35.6 s under joystick control with a mean tilt of 2.6°.
(d) On hardware the robot steps at the same frequency as in the gate (1.19 vs 1.25 Hz), but with about half the knee
swing. This points to more joint friction than modelled, which is the next thing to identify from the logs.*

The gate reproduced the first policy's frozen stance once leg-joint friction was added, which explained the
hardware failure. All hardware runs so far were in a safety gantry, with an operator's hand on the robot.

### In the validation gate

![Gate results](results/walk_results.png)

*(a) Paths of 15 s walks from rest: the heading-error input removed the drift. (b) The policy with the best training
curves (W3) put 40 % of its leg action power above 10 Hz and was rejected; the deployed and current policies stay
at 0.2-1.0 %. (c) Knee motion over the gait cycle compared with human walking. (d)-(f) Safety margins: without
the safety terms the gait prior made the robot penetrate its own capsules by 2.6 cm, twist its waist by 88° and
exceed a joint-speed limit (107 % at 0.8 m/s). With them: at least 4.8 cm of clearance, 7° of waist motion, peak
joint speed 87 % and torque 51 % of the limits.*

<img src="results/capsules.png" width="100%" alt="URDF collision shapes vs fitted capsules">

*Left: the URDF collision shapes. Right: capsules fitted to the link meshes, standing and walking.*

| Walking policy | Gate result | Main point |
|---|---|---|
| W0: proprioception only | fail: no gait with joint friction | stood still on the robot (6 trials) |
| W1: + gait clock | walks, drifts | first steps on the robot |
| W2: + actuator delay, quiet stance | pass | 35.6 s under joystick control on the robot |
| W3: + arm swing, Lipschitz penalty | fail: 40 % chatter | best training curves, rejected |
| W4: + 10× action rate, heading-error input | pass, walks straight | next hardware candidate |
| W5: + gait prior | fail: self-contact, joint-speed limit | style without safety |
| W6: + safety terms | pass | safe gait-prior candidate |

<img src="results/media/mujoco_stairs.gif" width="49%" alt="Stairs in MuJoCo">
<img src="results/media/sensor_view.gif" width="49%" alt="What the robot sees">

*Left: a terrain policy climbing 16 cm stairs in MuJoCo. Right: what the navigation policy sees: the depth image,
the fused camera + lidar map and its path.*

### Navigation among people (simulation)

![Navigation results](results/nav_results.png)

*Isaac Lab, identical dense layouts, mean ± 95 % CI over 5 layout seeds (3 training seeds for the policy trained
with people). With six pedestrians, training with people cut collisions by 37 % at the same success rate, and the
swept-disc stop beat a learned reach-avoid filter. In MuJoCo, with rendered sensors, drifting odometry and the
robot-side software, the policy reached 92 % of its goals with six pedestrians (a classical planner + MPPI: 55 %).*

<img src="results/sensor_maps.png" width="100%" alt="Camera, lidar and fused maps">

*Camera only, lidar only, the fused map the policy reads, and the true terrain. Each sensor alone is worse: with the
camera only collisions more than doubled; with the lidar only the robot reached 11 % fewer goals.*

## Status and next steps

- Hardware so far: walking in a safety gantry with hand support. Next: unassisted runs (10 per speed) for several
  policies that pass and fail the gate, to test statistically whether the gate predicts hardware.
- Identify the real joint friction from the robot logs and check whether it closes the knee-swing gap.
- Put the safer walking policies (W4, W6) and then the navigation layer on the robot: first static obstacles, then
  people walking prescribed routes.

## Code

[`code/`](code/) holds short excerpts of the capsule fitting, the self-collision and soft-limit penalties, the
gate's chatter test and the swept-disc stop.

## Built with

Isaac Lab (PPO, RSL-RL), MuJoCo, PyTorch, ONNX Runtime and the Unitree SDK. Human walking reference retargeted from
the LAFAN1 motion-capture dataset (Ubisoft La Forge).
