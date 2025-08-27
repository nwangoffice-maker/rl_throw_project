import numpy as np
from scipy.optimize import minimize, NonlinearConstraint

def plan_trajectory(
    model,
    data,
    initial_qpos: np.ndarray,
    ik_cost_fn,
    height_constraint_fn,
    steps: int = 200,
    height_lower: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    通用 IK + 插值规划器。

    Args:
      model, data: MjModel / MjData
      initial_qpos: (n,) 数组，当前 n 自由度关节角
      ik_cost_fn: callable(qpos, model, data) -> float，自定义的 IK 代价函数
      height_constraint_fn: callable(qpos, model, data) -> float，高度约束函数
      steps: 插值步数
      height_lower: 高度约束下界

    Returns:
      ik_qpos: (n,) 求解后的关节角
      q_traj: (steps, n) 线性插值轨迹
    """
    # 非线性高度约束
    height_constr = NonlinearConstraint(
        height_constraint_fn,   # 直接调用
        height_lower, np.inf
    )

    # 调用优化器
    res = minimize(
        fun=ik_cost_fn,
        x0=initial_qpos,
        method="SLSQP",
        constraints=[height_constr],
    )
    ik_qpos = res.x

    # 线性插值生成轨迹
    q_traj = np.linspace(initial_qpos, ik_qpos, steps)

    return ik_qpos, q_traj
