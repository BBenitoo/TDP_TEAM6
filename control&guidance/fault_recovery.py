from controller import Robot, Motion

# ----------------- 基础初始化 -----------------
robot = Robot()
timestep = int(robot.getBasicTimeStep())

camera = robot.getDevice("camera")
camera.enable(timestep)
camera.recognitionEnable(timestep)

imu = robot.getDevice("inertial unit")
imu.enable(timestep)

# motions
walk_forward = Motion("Forwards50.motion")
turn_left = Motion("TurnLeft40.motion")
turn_right = Motion("TurnRight40.motion")
stand_front = Motion("StandUpFromFront.motion")
shoot = Motion("Shoot.motion")
arms_down = Motion("WipeForehead.motion")

walk_forward.setLoop(True)
turn_left.setLoop(True)
turn_right.setLoop(True)

# ----------------- Fault Manager -----------------
class FaultManager:
    def __init__(self, fall_pitch_thresh=1.0, fall_confirm_steps=5, ball_lost_steps=60):
        # fall
        self.fall_pitch_thresh = fall_pitch_thresh
        self.fall_confirm_steps = fall_confirm_steps
        self.fall_counter = 0
        self.is_fallen = False
        self.is_recovering = False

        # ball lost
        self.ball_lost_steps = ball_lost_steps
        self.last_ball_seen_step = 0
        self.ball_lost = False

    def update_fall(self, roll, pitch, yaw):
        # 简单用 pitch 做阈值判断，你也可以加 roll
        if abs(pitch) > self.fall_pitch_thresh:
            self.fall_counter += 1
        else:
            # 只有在不处于恢复阶段时，才把计数清零
            if not self.is_recovering:
                self.fall_counter = 0
                self.is_fallen = False

        if self.fall_counter >= self.fall_confirm_steps:
            self.is_fallen = True

    def start_recovering(self):
        self.is_recovering = True

    def finish_recovering(self):
        self.is_recovering = False
        self.is_fallen = False
        self.fall_counter = 0

    def see_ball(self, step_count):
        self.last_ball_seen_step = step_count
        self.ball_lost = False

    def update_ball_lost(self, step_count):
        if step_count - self.last_ball_seen_step > self.ball_lost_steps:
            self.ball_lost = True

fault_mgr = FaultManager(
    fall_pitch_thresh=1.0,    # 跌倒角度阈值
    fall_confirm_steps=5,     # 连续5个step判断为跌倒
    ball_lost_steps=60        # 60个step没看到球就认为丢球（可根据 timestep 调）
)

# ----------------- motion 辅助函数 -----------------
def stop_all(except_motion=None):
    if except_motion is not walk_forward:
        try: walk_forward.stop()
        except: pass
    if except_motion is not turn_left:
        try: turn_left.stop()
        except: pass
    if except_motion is not turn_right:
        try: turn_right.stop()
        except: pass
    if except_motion is not shoot:
        try: shoot.stop()
        except: pass

def play_motion(motion, loop=False, arms_after=False, wait_steps=0):
    stop_all(except_motion=motion)
    try:
        motion.setLoop(loop)
    except:
        pass
    motion.play()
    for _ in range(wait_steps):
        robot.step(timestep)
    if arms_after:
        try:
            arms_down.setLoop(False)
            arms_down.play()
        except:
            pass

SMALL_ERROR = 80
BIG_ERROR = 200
KICK_THRESHOLD = 45

print("NAO running — controller with basic fault manager")

step_count = 0

while robot.step(timestep) != -1:
    step_count += 1

    # ----- 1) 更新 IMU，做跌倒检测 -----
    roll, pitch, yaw = imu.getRollPitchYaw()
    fault_mgr.update_fall(roll, pitch, yaw)

    # ----------  若正在起身，就暂时不做别的 ----------
    if is_recovering:
        # 起身动作是通过下面那段 for 循环一步步执行的，
        # 执行完会把 is_recovering 设回 False
        continue

    # 这里阈值可以大一点，比如 1.0 rad ≈ 57度
    FALL_PITCH_THRESH = 1.0

    if abs(pitch) > FALL_PITCH_THRESH:
        print("FALL DETECTED, pitch =", pitch)

        # 标记进入恢复阶段，禁止其他行为插进来
        is_recovering = True

        # 停止所有动作
        stop_all()

        # 2) 根据倒向选择起身动作
        try:
            if pitch > 0:
                # 身体向前 → 用从前起身
                print("Using StandUpFromFront.motion")
                stand_front.setLoop(False)
                stand_front.play()
            else:
                # 身体向后 → 用从背起身
                print("Using StandUpFromBack.motion")
                stand_back.setLoop(False)
                stand_back.play()
        except:
            pass

        # 3) 等待足够长的时间让起身动作完成
        #    80 步有时不够，你可以先试 120 或 150 看效果
        for _ in range(120):
            robot.step(timestep)

        # 4) 起身后不要先用 WipeForehead，先观察是否能站稳
        #    如果一定要把手臂放回下垂，可以用一个更稳定的 standing motion
        #    或者先啥也不做，确认能站起来再说。
        # try:
        #     arms_down.setLoop(False)
        #     arms_down.play()
        # except:
        #     pass

        # 5) 恢复结束，允许正常行为继续
        is_recovering = False
        continue

    # ----- 2) 视觉 / 球丢失检测 -----
    objects = camera.getRecognitionObjects()

    if objects:
        # 看到了球：更新 ball 状态
        fault_mgr.see_ball(step_count)
    else:
        # 没看到球：更新是否“丢球”
        fault_mgr.update_ball_lost(step_count)

    # 如果球丢失：进入搜索策略
    if fault_mgr.ball_lost or not objects:
        print("Ball lost or not visible → searching (turn left)")
        play_motion(turn_left, loop=True, arms_after=True)
        continue

    # ----- 3) 正常踢球逻辑（和你原来的一样） -----
    ball = objects[0]
    x, _ = ball.getPositionOnImage()
    width = camera.getWidth()
    center = width // 2
    error = x - center

    # 贴近就射门
    if ball.getSize()[0] > KICK_THRESHOLD:
        print("Ball close → SHOOT (using Shoot.motion)")
        stop_all(except_motion=shoot)
        try:
            shoot.setLoop(False)
            shoot.play()
        except:
            pass
        for _ in range(80):
            robot.step(timestep)
        try:
            arms_down.setLoop(False)
            arms_down.play()
        except:
            pass
        continue

    # 对齐 + 行走
    if abs(error) < SMALL_ERROR:
        print("Ball centered enough → walk")
        play_motion(walk_forward, loop=True, arms_after=True)

    elif abs(error) < BIG_ERROR:
        if error < 0:
            print("Ball slightly left → walk + small left correction")
            play_motion(walk_forward, loop=True, arms_after=False)
            try:
                turn_left.setLoop(False)
                stop_all(except_motion=turn_left)
                turn_left.play()
            except:
                pass
            for _ in range(6):
                robot.step(timestep)
            try:
                arms_down.setLoop(False)
                arms_down.play()
            except:
                pass
        else:
            print("Ball slightly right → walk + small right correction")
            play_motion(walk_forward, loop=True, arms_after=False)
            try:
                turn_right.setLoop(False)
                stop_all(except_motion=turn_right)
                turn_right.play()
            except:
                pass
            for _ in range(6):
                robot.step(timestep)
            try:
                arms_down.setLoop(False)
                arms_down.play()
            except:
                pass
    else:
        if error < 0:
            print("Ball far left → full left turn")
            play_motion(turn_left, loop=True, arms_after=True)
        else:
            print("Ball far right → full right turn")
            play_motion(turn_right, loop=True, arms_after=True)