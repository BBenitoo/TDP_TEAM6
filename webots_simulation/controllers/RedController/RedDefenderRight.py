import os, sys
currentdir = os.path.dirname(os.path.realpath(__file__))
parentdir = os.path.dirname(currentdir)
sys.path.append(parentdir)

from Base.SoccerRobotBase import SoccerRobot
from Utils.Consts import TIME_STEP
from Utils import Functions

class DefenderRight(SoccerRobot):
  def run(self):
    self.printSelf()

    HOME = [-1.6, 0.9]   # 右后卫防守站位(红队半场)，你可微调 x/y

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

      chase = self._should_chase_as_backup(ball, me)

      self._avoid_teammates(me, min_d=0.35)

      if (ball is None) or (not chase):
        self._go_home_and_face_ball(HOME, ball, me)
        continue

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

  def _should_chase_as_backup(self, ball, me):
    if ball is None:
      return False

    robots = self.world.get("robots", {})
    fw = robots.get("RED_FW", None)
    dl = robots.get("RED_DEF_L", None)

    if fw is not None:
      fw_dist = Functions.calculateDistance([ball[0], ball[1]], [fw[0], fw[1], fw[2]])
      fw_fallen = fw[2] < 0.20
      if (not fw_fallen) and (fw_dist < 3.0):
        return False

    my_dist = Functions.calculateDistance(ball, me)

    dl_dist = 1e9
    if dl is not None:
      dl_dist = Functions.calculateDistance([ball[0], ball[1]], [dl[0], dl[1], dl[2]])

    return my_dist <= dl_dist

  def _go_home_and_face_ball(self, home_xy, ball, me_xyz):
    yaw = self.getRollPitchYaw()[2]

    target = home_xy
    if ball is not None:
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

  def _avoid_teammates(self, me, min_d=0.35):
    robots = self.world.get("robots", {})
    for mate in ("RED_FW", "RED_DEF_L"):
      p = robots.get(mate, None)
      if p is None:
        continue
      d = Functions.calculateDistance([p[0], p[1]], [me[0], me[1]])
      if d < min_d:
        if p[1] > me[1]:
          self.applyMotion(self.motions.sideStepRight)
        else:
          self.applyMotion(self.motions.sideStepLeft)
        return

  def decideMotion(self, ballCoordinate, selfCoordinate):
    return self.motions.forwards50
