import os, sys
currentdir = os.path.dirname(os.path.realpath(__file__))
parentdir = os.path.dirname(currentdir)
sys.path.append(parentdir)

from Base.SoccerRobotBase import SoccerRobot
from Utils.Consts import TIME_STEP
from Utils import Functions

class DefenderLeft(SoccerRobot):
  def run(self):
    self.printSelf()

    HOME = [-1.6, -0.9]   # 左后卫防守站位(红队半场)，你可微调 x/y

    while self.robot.step(TIME_STEP) != -1:
      ok = self.getSupervisorData()
      if not ok:
        self.applyMotion(self.motions.standInit)
        continue

      ball = self.getBallEstimate()
      me = self.getSelfCoordinate()

      if self.isFallen(me):
        self.applyMotion(self.getStandUpMotion())
        continue

      # ---------- 机制A：判断我是否允许追球 ----------
      chase = self._should_chase_as_backup(ball, me)

      # ---------- 简单“避队友”减少推搡 ----------
      # 离队友(RED_DEF_R / RED_FW)太近就侧移让开
      self._avoid_teammates(me, min_d=0.35)

      if (ball is None) or (not chase):
        # 不追球：回防守站位 + 面向球（不挤在一起）
        self._go_home_and_face_ball(HOME, ball, me)
        continue

      # ---------- 追球逻辑（只有接管时才走这段） ----------
      yaw = self.getRollPitchYaw()[2]
      turn = Functions.calculateTurningAngleAccordingToRobotHeading(ball, me, yaw)
      dist = Functions.calculateDistance(ball, me)

      if dist <= 0.30:
        if abs(turn) > 10:
          tm = self.getTurningMotion(turn)
          self.applyMotion(tm if tm is not None else self.motions.standInit)
        else:
          self.applyMotion(self.pick_kick_motion("RED", me, ball))
        continue

      if abs(turn) > 75:
        tm = self.getTurningMotion(turn)
        self.applyMotion(tm if tm is not None else self.motions.standInit)
      else:
        self.applyMotion(self.motions.forwards50)

  # ========== 机制A：后卫接管条件 ==========
  def _should_chase_as_backup(self, ball, me):
    if ball is None:
      return False

    robots = self.world.get("robots", {})
    fw = robots.get("RED_FW", None)
    dr = robots.get("RED_DEF_R", None)

    # 若主前锋存在且没倒地且离球不算太远 -> 我不追球
    if fw is not None:
      fw_dist = Functions.calculateDistance([ball[0], ball[1]], [fw[0], fw[1], fw[2]])
      fw_fallen = fw[2] < 0.20
      if (not fw_fallen) and (fw_dist < 3.0):
        return False

    # 主前锋失效：谁离球最近谁追
    my_dist = Functions.calculateDistance(ball, me)

    dr_dist = 1e9
    if dr is not None:
      dr_dist = Functions.calculateDistance([ball[0], ball[1]], [dr[0], dr[1], dr[2]])

    return my_dist <= dr_dist

  # ========== 不追球：回站位 + 面向球 ==========
  def _go_home_and_face_ball(self, home_xy, ball, me_xyz):
    yaw = self.getRollPitchYaw()[2]

    target = home_xy
    if ball is not None:
      # 站位时也尽量面向球（别背对）
      target_face = [ball[0], ball[1]]
      turn_face = Functions.calculateTurningAngleAccordingToRobotHeading(target_face, me_xyz, yaw)
      if abs(turn_face) > 25:
        tm = self.getTurningMotion(turn_face)
        self.applyMotion(tm if tm is not None else self.motions.standInit)
        return

    turn = Functions.calculateTurningAngleAccordingToRobotHeading(target, me_xyz, yaw)
    dist = Functions.calculateDistance(target, me_xyz)

    if dist < 0.25:
      self.applyMotion(self.motions.standInit)
      return

    if abs(turn) > 75:
      tm = self.getTurningMotion(turn)
      self.applyMotion(tm if tm is not None else self.motions.standInit)
    else:
      self.applyMotion(self.motions.forwards50)

  # ========== 避队友：减少推搡 ==========
  def _avoid_teammates(self, me, min_d=0.35):
    robots = self.world.get("robots", {})
    for mate in ("RED_FW", "RED_DEF_R"):
      p = robots.get(mate, None)
      if p is None:
        continue
      d = Functions.calculateDistance([p[0], p[1]], [me[0], me[1]])
      if d < min_d:
        # 谁在左边就往右侧移，谁在右边就往左侧移
        if p[1] > me[1]:
          self.applyMotion(self.motions.sideStepRight)
        else:
          self.applyMotion(self.motions.sideStepLeft)
        return  # 本帧让一次就够了

  def decideMotion(self, ballCoordinate, selfCoordinate):
    return self.motions.forwards50
