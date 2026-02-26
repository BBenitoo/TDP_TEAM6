import os, sys
currentdir = os.path.dirname(os.path.realpath(__file__))
parentdir = os.path.dirname(currentdir)
sys.path.append(parentdir)

from Base.SoccerRobotBase import SoccerRobot
from Utils.Consts import TIME_STEP
from Utils import Functions

class Forward(SoccerRobot):
  def run(self):
    self.printSelf()

    while self.robot.step(TIME_STEP) != -1:
      ok = self.getSupervisorData()
      if not ok:
        # 没数据也别“站死”，给一点前进，避免看起来不动
        self.applyMotion(self.motions.forwards50)
        continue

      ball = self.getBallEstimate()

      
      if ball is None:
        self.applyMotion(self.motions.forwards50)
        continue

      me = self.getSelfCoordinate()
      if self.isFallen(me):
        self.applyMotion(self.getStandUpMotion())
        continue

      yaw = self.getRollPitchYaw()[2]
      turn = Functions.calculateTurningAngleAccordingToRobotHeading(ball, me, yaw)
      dist = Functions.calculateDistance(ball, me)

      # ✅ 很近：站定 -> 对准 -> 踢（你要求：检测到球后站定踢）
      if dist <= 0.30:
        if abs(turn) > 10:
          self.applyMotion(self.motions.standInit)
          tm = self.getTurningMotion(turn)
          self.applyMotion(tm if tm is not None else self.motions.standInit)
        else:
          self.applyMotion(self.pick_kick_motion("RED", me, ball))
        continue

      # ✅ 中距离：角度很歪才转，不然直接走（减少转圈）
      if abs(turn) > 75:
        tm = self.getTurningMotion(turn)
        self.applyMotion(tm if tm is not None else self.motions.standInit)
      else:
        self.applyMotion(self.motions.forwards50)

  def decideMotion(self, ballCoordinate, selfCoordinate):
    return self.motions.forwards50
