import os, sys
currentdir = os.path.dirname(os.path.realpath(__file__))
parentdir = os.path.dirname(currentdir)
sys.path.append(parentdir)

from Base.SoccerRobotBase import SoccerRobot
from Utils.Consts import TIME_STEP
from Utils import Functions

class Goalkeeper(SoccerRobot):
    def run(self):
        self.printSelf()

        X_GOAL = -4.45   # 红队球门的x坐标
        Y_LIMIT = 0.95   # 门框的y范围

        while self.robot.step(TIME_STEP) != -1:
            if not self.isNewBallDataAvailable():
                self.applyMotion(self.motions.standInit)
                continue

            self.getSupervisorData()
            ball = self.getBallEstimate()
            me = self.getSelfCoordinate()

            if ball is None:
                self.applyMotion(self.motions.standInit)
                continue

            if self.isFallen(me):
                self.applyMotion(self.getStandUpMotion())
                continue

            vx, vy = self.getBallVelocityEstimate()
            dist = Functions.calculateDistance(ball, me)

            # 1) 如果球离守门员非常近，进行大脚解围
            if dist < 0.35:
                self.applyMotion(self.motions.longShoot)  # 大脚解围
                continue

            # 2) 判断球是否朝红门飞来
            coming_to_goal = (vx < -0.05) and (ball[0] < -2.0)

            if coming_to_goal:
                # 预测球到达门线的y坐标
                if abs(vx) < 1e-3:  # 如果vx非常小，避免除以零
                    y_pred = ball[1]
                else:
                    t = (X_GOAL - ball[0]) / vx  # 计算球到达门线的时间   （匀速运动？）
                    y_pred = ball[1] + vy * t  # 预测y坐标

                # 限制y坐标在门框范围内    （范围）
                if y_pred > Y_LIMIT:
                    y_pred = Y_LIMIT
                if y_pred < -Y_LIMIT:
                    y_pred = -Y_LIMIT

                # 目标点：门线上的拦截点
                target = [X_GOAL + 0.15, y_pred]  # 稍微站在门线前一点
                yaw = self.getRollPitchYaw()[2]
                turn = Functions.calculateTurningAngleAccordingToRobotHeading(target, me, yaw)

                # 如果需要转向目标
                if abs(turn) > 20:
                    tm = self.getTurningMotion(turn)
                    self.applyMotion(tm if tm is not None else self.motions.standInit)
                    print("Turning to intercept: turn=%.1f deg" % (turn))
                else:
                    # 根据y差值决定往哪侧移
                    dy = target[1] - me[1]
                    if dy > 0.12:
                        self.applyMotion(self.motions.sideStepLeft)
                    elif dy < -0.12:
                        self.applyMotion(self.motions.sideStepRight)
                    else:
                        self.applyMotion(self.motions.standInit)

                # 如果球非常接近，可以添加扑救动作（例如扑向左或右）
                if dist < 0.35:
                    # 示例：如果球离门很近，可以执行扑救动作
                    # if abs(dy) > 0.35 and dist < 0.8: play diveLeft or diveRight motion
                    pass

            else:
                # 球不危险：守门员回到中路站位
                dy = 0.0 - me[1]
                if dy > 0.12:
                    self.applyMotion(self.motions.sideStepLeft)
                elif dy < -0.12:
                    self.applyMotion(self.motions.sideStepRight)
                else:
                    self.applyMotion(self.motions.standInit)

    def decideMotion(self, ballCoordinate, selfCoordinate):
        return self.motions.standInit




'''
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class Goalkeeper(SoccerRobot):
    """
    Red Team Goalkeeper (robust / low-jitter version)

    Key ideas:
    - Action lock & cooldown to reduce jitter
    - Danger detection using time-to-goalline and y prediction
    - Two positioning modes: intercept vs home/track
    """

    def __init__(self, robot):
        super().__init__(robot)
        # motion lock: don't switch behaviors too frequently
        self._lock_until = 0.0
        self._last_motion_name = ""

        # hysteresis to reduce left-right oscillation
        self._side_step_dir = 0  # -1 right, +1 left, 0 none

    # -------------------- motion helpers --------------------
    def _now(self):
        # Webots Robot.getTime() returns seconds
        return float(self.robot.getTime())

    def _is_locked(self):
        # If a long motion is running OR within cooldown, keep it
        if self.currentlyMoving and (not self.currentlyMoving.isOver()):
            # Always let recovery / kick motions finish
            if self.currentlyMoving.name in ["standUpFromFront", "standUpFromBack", "longShoot", "shoot", "rightShoot"]:
                return True
        return self._now() < self._lock_until

    def _apply_with_cooldown(self, motion, cooldown_s=0.15):
        # Apply motion and lock for cooldown
        if motion is None:
            motion = self.motions.standInit
        self.applyMotion(motion)
        self._lock_until = self._now() + float(cooldown_s)
        self._last_motion_name = motion.name

    # -------------------- goalie logic --------------------
    def run(self):
        self.printSelf()

        # Field / goal geometry (red goal at negative x)
        X_GOAL_LINE = -4.45
        X_HOME = -4.20            # goalkeeper "home" x position
        Y_POST_LIMIT = 0.95       # post y range (approx)
        Y_SAFE = 0.85             # keep a little inside the post range

        # Intercept settings
        X_INTERCEPT = X_GOAL_LINE + 0.15  # stand slightly in front of goal line
        MAX_INTERCEPT_T = 2.8             # ignore predictions too far in future
        MIN_INTERCEPT_T = 0.05

        # Danger gates
        DANGER_VX = -0.03         # ball moving towards red goal (negative vx)
        DANGER_X = -1.6           # ball must be in our half-ish

        # Clear ball threshold
        CLEAR_DIST = 0.40

        # Side step hysteresis thresholds
        MOVE_START = 0.10
        MOVE_STOP = 0.04

        while self.robot.step(TIME_STEP) != -1:
            # If we are in a locked motion or cooldown window, just continue it
            if self._is_locked():
                self.startMotion()
                continue

            # Need new ball data from supervisor
            if not self.isNewBallDataAvailable():
                self._apply_with_cooldown(self.motions.standInit, cooldown_s=0.10)
                continue

            self.getSupervisorData()
            ball = self.getBallEstimate()
            me = self.getSelfCoordinate()

            if ball is None:
                self._apply_with_cooldown(self.motions.standInit, cooldown_s=0.10)
                print("No ball data")
                continue

            # Fall recovery has the highest priority
            if self.isFallen(me):
                self._apply_with_cooldown(self.getStandUpMotion(), cooldown_s=0.30)
                continue

            # Basic estimates
            vx, vy = self.getBallVelocityEstimate()
            dist = Functions.calculateDistance(ball, me)
            print("dist=%.2f" % (dist))

            # 1) If ball is very close: clear immediately
            if dist < CLEAR_DIST:
                self._apply_with_cooldown(self.motions.longShoot, cooldown_s=0.60)
                print("CLEAR! dist=%.2f" % dist)
                continue

            # 2) Determine if ball is coming to goal (danger)
            coming_to_goal = (vx < DANGER_VX) and (ball[0] < DANGER_X)

            # Predict y when ball reaches goal line (simple linear model)
            y_pred = None
            t_hit = None
            if coming_to_goal and abs(vx) > 1e-4:
                t_hit = (X_GOAL_LINE - ball[0]) / vx  # vx negative, so t_hit should be positive
                if MIN_INTERCEPT_T < t_hit < MAX_INTERCEPT_T:
                    y_pred = ball[1] + vy * t_hit

            # Only treat as "true danger" if predicted y is within/near posts
            true_danger = False
            if y_pred is not None:
                if abs(y_pred) <= (Y_POST_LIMIT + 0.20):
                    true_danger = True

            # 3) Choose target position
            if true_danger:
                print("DANGER! t_hit=%.2f s, y_pred=%.2f" % (t_hit, y_pred))
                # Intercept point on goal line
                y_target = clamp(y_pred, -Y_SAFE, Y_SAFE)
                target = [X_INTERCEPT, y_target]

                # First align body to target direction (avoid sideways drift)
                yaw = self.getRollPitchYaw()[2]
                turn = Functions.calculateTurningAngleAccordingToRobotHeading(target, me, yaw)

                if abs(turn) > 22:
                    tm = self.getTurningMotion(turn)
                    print("Turning to intercept: turn=%.1f deg" % (turn))
                    self._apply_with_cooldown(tm if tm is not None else self.motions.standInit, cooldown_s=0.18)
                    continue

                # Then side-step to match y
                dy = y_target - me[1]

                # hysteresis: once we choose a direction, keep until close enough
                if self._side_step_dir == 0:
                    if dy > MOVE_START:
                        self._side_step_dir = +1
                    elif dy < -MOVE_START:
                        self._side_step_dir = -1
                else:
                    if abs(dy) < MOVE_STOP:
                        self._side_step_dir = 0

                if self._side_step_dir == +1:
                    self._apply_with_cooldown(self.motions.sideStepLeft, cooldown_s=0.12)
                elif self._side_step_dir == -1:
                    self._apply_with_cooldown(self.motions.sideStepRight, cooldown_s=0.12)
                else:
                    self._apply_with_cooldown(self.motions.standInit, cooldown_s=0.10)

            else:
                # Not immediate danger: go home (x fixed) and lightly track ball y
                # Track factor keeps GK relevant without overcommitting
                print("Safe. Returning home and tracking ball. ball_x=%.2f" % ball[0])

                track_factor = 0.55
                y_home = clamp(ball[1] * track_factor, -0.55, 0.55)

                # Keep within goal area lane
                target = [X_HOME, y_home]

                # Face forward (towards opponent side). For red GK, "forward" is +x direction.
                # We'll just align to a point ahead on +x axis to keep consistent heading.
                face_point = [me[0] + 1.0, me[1]]

                yaw = self.getRollPitchYaw()[2]
                turn = Functions.calculateTurningAngleAccordingToRobotHeading(face_point, me, yaw)
                if abs(turn) > 30:
                    tm = self.getTurningMotion(turn)
                    print("Turning to home/track: turn=%.1f deg" % (turn))
                    self._apply_with_cooldown(tm if tm is not None else self.motions.standInit, cooldown_s=0.18)
                    continue

                # Adjust y first (side steps)
                dy = target[1] - me[1]
                if dy > MOVE_START:
                    self._apply_with_cooldown(self.motions.sideStepLeft, cooldown_s=0.12)
                    print("Moving left to track ball: dy=%.2f" % dy)
                elif dy < -MOVE_START:
                    self._apply_with_cooldown(self.motions.sideStepRight, cooldown_s=0.12)
                    print("Moving right to track ball: dy=%.2f" % dy)
                else:
                    self._apply_with_cooldown(self.motions.standInit, cooldown_s=0.10)
                    print("Holding position: dy=%.2f" % dy)

    def decideMotion(self, ballCoordinate, selfCoordinate):
        # Not used (we drive behavior in run())
        return self.motions.standInit
        '''