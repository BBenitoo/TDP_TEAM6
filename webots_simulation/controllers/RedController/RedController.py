"""
Red Team Main Controller.
This controller should be selected as controller for Red team robots.
Roles will be assigned automatically for each robot.
"""

import sys
import os

# 1. 获取当前脚本（RedController.py）的绝对路径
current_script_path = os.path.abspath(__file__)
# 2. 逐级向上回溯，获取项目根目录（RoboCupSoccer-main/）
# 目录层级：RedController.py -> RedController/ -> controllers/ -> RoboCupSoccer-main/
red_controller_dir = os.path.dirname(current_script_path)  # 得到RedController/目录路径
controllers_dir = os.path.dirname(red_controller_dir)     # 得到controllers/目录路径
project_root_dir = os.path.dirname(controllers_dir)       # 得到项目根目录RoboCupSoccer-main/
# 3. 将项目根目录添加到Python的模块搜索路径（优先搜索，避免路径冲突）
if project_root_dir not in sys.path:
    sys.path.insert(0, project_root_dir)


from controller import Robot
from RedGoalkeeper import Goalkeeper
from RedDefenderLeft import DefenderLeft
from RedDefenderRight import DefenderRight
from RedForward import Forward

# Create the Robot instance.
robot = Robot()
# Get the Robot Name to find the role.
robotName = robot.getName()

# Compare the Robot Name and assign the role.
if robotName == "RED_GK":
    robotController = Goalkeeper(robot)
elif robotName == "RED_DEF_L":
    robotController = DefenderLeft(robot)
elif robotName == "RED_DEF_R":
    robotController = DefenderRight(robot)
else:
    robotController = Forward(robot)

# Run the Robot Controller.
robotController.run()