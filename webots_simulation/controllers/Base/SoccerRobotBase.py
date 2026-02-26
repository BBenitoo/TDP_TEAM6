import os, sys
from abc import ABC, abstractmethod
import struct
import math

currentdir = os.path.dirname(os.path.realpath(__file__))
parentdir = os.path.dirname(currentdir)
if parentdir not in sys.path:
  sys.path.append(parentdir)

from controller import Motion
from Utils.Consts import TIME_STEP, Motions
from Utils import Functions

ROBOT_ORDER = [
  "RED_GK",
  "RED_DEF_L",
  "RED_DEF_R",
  "RED_FW",
  "BLUE_GK",
  "BLUE_DEF",
  "BLUE_FW_L",
  "BLUE_FW_R",
]

class SoccerRobot(ABC):
  def __init__(self, robot):
    self.robot = robot
    self.name = robot.getName()

    # Devices
    self.gps = robot.getDevice("gps")
    self.gps.enable(TIME_STEP)

    self.receiver = robot.getDevice("receiver")
    self.receiver.enable(TIME_STEP)
    self.receiver.setChannel(0)   
    self.emitter = robot.getDevice("emitter")
    self.emitter.setChannel(0)    
    self.inertialUnit = robot.getDevice("inertial unit")
    self.inertialUnit.enable(TIME_STEP)

    self.ultrasound = [robot.getDevice("Sonar/Left"), robot.getDevice("Sonar/Right")]
    self.ultrasound[0].enable(TIME_STEP)
    self.ultrasound[1].enable(TIME_STEP)

    self.supervisorData = None
    #self.world = {"ball": None, "robots": {}}

    # foot bump sensors
    self.bumpers = {
      "bumperLL": robot.getDevice('LFoot/Bumper/Left'),
      "bumperLR": robot.getDevice('LFoot/Bumper/Right'),
      "bumperRL": robot.getDevice('RFoot/Bumper/Left'),
      "bumperRR": robot.getDevice('RFoot/Bumper/Right')
    }
    for b in self.bumpers.values():
      b.enable(TIME_STEP)

    self.cameraTop = robot.getDevice("CameraTop")
    self.cameraBottom = robot.getDevice("CameraBottom")
    self.cameraTop.enable(TIME_STEP)
    self.cameraBottom.enable(TIME_STEP)

    # Motions / queue
    self.motions = Motions()
    self.currentlyMoving = None
    self.motionQueue = [self.motions.standInit]

    # World data
    self.world = {
      "ball": None,          # [x,y]
      "robots": {},          # name -> (x,y,z)
      "ballOwner": "",
      "ballPriority": "N",
    }

    self.ballTracker = Functions.BallTracker()

    # Start initial pose
    self.startMotion()

  # ------------ abstract ------------
  @abstractmethod
  def decideMotion(self, ballCoordinate, selfCoordinate) -> Motion:
    pass

  # ------------ helpers ------------
  def printSelf(self) -> None:
    print("Hello! This is robot", self.name)

  def getSelfCoordinate(self) -> list:
    v = self.gps.getValues()
    return [v[0], v[1], v[2]]

  def getRollPitchYaw(self) -> list:
    return self.inertialUnit.getRollPitchYaw()

  def isNewBallDataAvailable(self) -> bool:
    return self.receiver.getQueueLength() > 0

  def getBallData(self) -> list:
    if self.world["ball"] is None:
      return [0.0, 0.0]
    return self.world["ball"]

  def getBallOwner(self) -> str:
    return self.world.get("ballOwner", "")

  def getBallPriority(self) -> str:
    return self.world.get("ballPriority", "N")

  def getRobotFromSupervisor(self, robotName: str):
    return self.world["robots"].get(robotName, None)

  def getLeftSonarValue(self) -> float:
    return self.ultrasound[0].getValue()

  def getRightSonarValue(self) -> float:
    return self.ultrasound[1].getValue()

  # ------------ fall / goal ------------
  def isFallen(self, selfCoordinate) -> bool:
    return selfCoordinate[2] < 0.2

  def getStandUpMotion(self):
    if self.getLeftSonarValue() == 2.55 and self.getRightSonarValue() == 2.55:
      return self.motions.standUpFromBack
    return self.motions.standUpFromFront

  def checkGoal(self) -> int:
    ball = self.getBallEstimate()
    if ball is None:
      return 0

    if abs(ball[0]) > 4.5 and abs(ball[1]) < 1.35:
      if ball[0] > 4.5:
        return 1 if self.name.startswith("R") else -1
      else:
        return 1 if self.name.startswith("B") else -1
    return 0

  # ------------ motion queue ------------
  def interruptMotion(self) -> None:
    if self.currentlyMoving and (not self.currentlyMoving.isOver()):
      self.currentlyMoving.stop()

  def startMotion(self) -> None:
    if (self.currentlyMoving is None) or self.currentlyMoving.isOver():
      if len(self.motionQueue) > 0:
        m = self.motionQueue.pop(0)
        m.play()
        self.currentlyMoving = m

  def addMotionToQueue(self, motion) -> None:
    self.motionQueue.append(motion)

  def clearMotionQueue(self) -> None:
    self.motionQueue.clear()

  def isNewMotionValid(self, newMotion) -> bool:
    if newMotion is None:
      return False
    if self.currentlyMoving and (not self.currentlyMoving.isOver()) and newMotion.name == self.currentlyMoving.name:
      return False
    return True

  def applyMotion(self, decidedMotion):
    if not self.isNewMotionValid(decidedMotion):
      self.startMotion()
      return
    self.clearMotionQueue()
    self.addMotionToQueue(decidedMotion)
    self.startMotion()

  # ------------ turning / align ------------
  def getTurningMotion(self, turningAngleDeg):
  # 小角度：轻微调整，避免原地转圈
    if turningAngleDeg > 55:
      return self.motions.turnLeft60
    elif turningAngleDeg > 25:
      return self.motions.turnLeft20
    elif turningAngleDeg > 10:
      return self.motions.turnLeft10

    elif turningAngleDeg < -55:
      return self.motions.turnRight60
    elif turningAngleDeg < -25:
      return self.motions.turnRight40
    elif turningAngleDeg < -10:
      return self.motions.turnRight10_V2

    return None



  def align_to_target(self, targetXY, selfXYZ, tolerance_deg=12.0):
    yaw = self.getRollPitchYaw()[2]
    turn = Functions.calculateTurningAngleAccordingToRobotHeading(targetXY, selfXYZ, yaw)
    if abs(turn) <= tolerance_deg:
      return self.motions.standInit
    m = self.getTurningMotion(turn)
    return m if m is not None else self.motions.standInit

  # ------------ supervisor data ------------
  def getSupervisorData(self):
    #  队列空就直接返回
    if self.receiver.getQueueLength() == 0:
      return False

    msg = self.receiver.getBytes()

    fmt = 'dd9ss24d'
    expected = struct.calcsize(fmt)  # 应该是 224
    if len(msg) != expected:
      self.receiver.nextPacket()
      return False

    data = struct.unpack(fmt, msg)
    self.supervisorData = data
    self.receiver.nextPacket()

    #  更新世界数据（球坐标）
    ball_x = float(data[0])
    ball_y = float(data[1])
    self.world["ball"] = [ball_x, ball_y]

    #  更新机器人坐标（24d = 8 robots * 3d）
    # data 的前面 dd + 9s + s = 2 + 2 = 4 个字段，所以 24d 从 index=4 开始
    base = 4
    robots = {}
    for i, name in enumerate(ROBOT_ORDER):
      x = float(data[base + i*3 + 0])
      y = float(data[base + i*3 + 1])
      z = float(data[base + i*3 + 2])
      robots[name] = (x, y, z)
    self.world["robots"] = robots

    # （可选）如果你原项目有 ballOwner / ballPriority，这里再解析设置
    # self.world["ballOwner"] = ...
    # self.world["ballPriority"] = ...

    #  更新 tracker（避免 ballEstimate 断档）
    try:
      self.ballTracker.update([ball_x, ball_y])
    except Exception:
      pass

    return True


  # ------------ kick chooser ------------
  def pick_kick_motion(self, team: str, selfXYZ, ballXY):
    opp_goal_x = -4.5 if team == "BLUE" else 4.5
    dist_to_goal = abs(opp_goal_x - ballXY[0])
    if dist_to_goal > 2.5:
      return self.motions.longShoot
    if ballXY[1] < selfXYZ[1]:
      return self.motions.rightShoot
    return self.motions.shoot
  def getBallEstimate(self):
    # 1) 如果 Supervisor 数据已经更新过，直接用
    if self.world.get("ball") is not None:
      return self.world["ball"]

    # 2) 退化：如果 tracker 有历史，用预测值
    if hasattr(self, "ballTracker") and self.ballTracker is not None:
      # BallTracker 里一般会存 last position/velocity；没有就返回 None
      if hasattr(self.ballTracker, "position"):
        p = self.ballTracker.position
        return [float(p[0]), float(p[1])]

    return None
  def compute_target_avoid_opponents(self, ball, me, opponent_prefix, repel_radius=0.8, repel_gain=0.9):
    # opponent_prefix: "BLUE" 或 "RED"
    robots = self.world.get("robots", {})
    rx, ry = 0.0, 0.0

    for name, (x, y, z) in robots.items():
      if not name.startswith(opponent_prefix):
        continue
      dx = me[0] - x
      dy = me[1] - y
      d2 = dx*dx + dy*dy
      if d2 < 1e-6:
        continue
      d = math.sqrt(d2)
      if d > repel_radius:
        continue

      # 越近排斥越强
      w = repel_gain * (repel_radius - d) / repel_radius
      rx += (dx / d) * w
      ry += (dy / d) * w

    # 目标点：球位置 + 排斥偏移（让你绕开人再接近球）
    return [ball[0] + rx, ball[1] + ry]
  def getBallVelocityEstimate(self):
    # 若 tracker 有 velocity 就用
    if hasattr(self, "ballTracker") and hasattr(self.ballTracker, "velocity"):
      v = self.ballTracker.velocity
      return [float(v[0]), float(v[1])]

    # 否则差分
    if not hasattr(self, "_last_ball"):
      self._last_ball = None
      return [0.0, 0.0]

    dt = TIME_STEP / 1000.0
    if self._last_ball is None or self.world.get("ball") is None:
      self._last_ball = self.world.get("ball")
      return [0.0, 0.0]

    vx = (self.world["ball"][0] - self._last_ball[0]) / dt
    vy = (self.world["ball"][1] - self._last_ball[1]) / dt
    self._last_ball = self.world["ball"]
    return [vx, vy]
