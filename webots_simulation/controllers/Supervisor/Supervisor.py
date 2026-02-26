"""
Supervisor Controller.
"""
# ❶ 完整添加路径配置（无遗漏，动态回溯到项目根目录）
import sys
import os

KICKOFF = {
  "SOCCERBALL": ([0.0, 0.0, 0.08], [0, 0, 1, 0]),

  "RED_GK":     ([-4.2,  0.0, 0.33], [0, 0, 1, 0]),
  "RED_DEF_L":  ([-2.2,  0.6, 0.33], [0, 0, 1, 0]),
  "RED_DEF_R":  ([-2.2, -0.6, 0.33], [0, 0, 1, 0]),
  "RED_FW":     ([-0.6,  0.0, 0.33], [0, 0, 1, 0]),

  "BLUE_GK":    ([ 4.2,  0.0, 0.33], [0, 0, 1, 3.14159]),
  "BLUE_DEF":   ([ 2.2,  0.0, 0.33], [0, 0, 1, 3.14159]),
  "BLUE_FW_L":  ([ 0.6,  0.4, 0.33], [0, 0, 1, 3.14159]),
  "BLUE_FW_R":  ([ 0.6, -0.4, 0.33], [0, 0, 1, 3.14159]),
}


# 获取当前脚本（supervisor.py）的绝对路径
current_script_path = os.path.abspath(__file__)
# 逐级回溯：supervisor/ → controllers/ → RoboCupSoccer-main/（项目根目录）
script_dir = os.path.dirname(current_script_path)  # supervisor/ 目录
controllers_dir = os.path.dirname(script_dir)     # controllers/ 目录
project_root = os.path.dirname(controllers_dir)   # 项目根目录

# ❷ 优先将项目根目录加入sys.path（确保controllers被识别为顶层模块）
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # insert(0)确保优先搜索，避免冲突

# ❸ 改为完整绝对导入（解决ModuleNotFoundError）
from controller import Supervisor
from controllers.Base.SupervisorBase import SupervisorBase
from controllers.Utils.Consts import TIME_STEP
from Scoreboard import Scoreboard

# 后续原有业务代码不变

from Base.SupervisorBase import SupervisorBase
from Utils.Consts import (TIME_STEP, Motions)
#from Scoreboard import Scoreboard

supervisor = SupervisorBase()
scoreboard = Scoreboard()

def reset_to_kickoff(supervisor):
  def set_pose(def_name, t, r):
    node = supervisor.getFromDef(def_name)
    if node is None:
      print(f"[RESET] DEF not found: {def_name}")
      return
    node.getField("translation").setSFVec3f(t)
    node.getField("rotation").setSFRotation(r)
    node.resetPhysics()

  for def_name, (t, r) in KICKOFF.items():
    set_pose(def_name, t, r)
reset_to_kickoff(supervisor)

while supervisor.step(TIME_STEP) != -1:
    # The following code must be run to send the ball data to robots via emitter.
    # print("Robot RED_FW: ", supervisor.getRobotPosition("RED_FW"))
    scoreboard.updateScoreboard(supervisor)
    supervisor.sendSupervisorData()
    #print("Supervisor: ", supervisor.getBallPosition())
    
