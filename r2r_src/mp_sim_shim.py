import math
import MatterSim

class ScalarLikeSim:
    def __init__(self, rendering=False, batch_size=1):
        self.sim = MatterSim.Simulator()
        self.sim.setRenderingEnabled(bool(rendering))
        # 一律走 batch=1，保持上层逻辑最小改动
        if hasattr(self.sim, "setBatchSize"):
            self.sim.setBatchSize(batch_size)
        # 有的构建里没有 setPreloadingEnabled；没就跳过
        if hasattr(self.sim, "setPreloadingEnabled"):
            self.sim.setPreloadingEnabled(False)
        # 记录 batch API 是否可用，方便运行时兼容旧版本
        self._has_batch_api = hasattr(self.sim, "newEpisodeBatch")
        # 注意：不在这里调用 initialize，交给上层在设置完相机/离散角度后再初始化

    def newEpisode(self, scanId, viewpointId, heading, elevation=0.0):
        # 上层给的是标量，这里装成长度1的 list
        if self._has_batch_api:
            self.sim.newEpisodeBatch([scanId], [viewpointId], [float(heading)], [float(elevation)])
        else:
            self.sim.newEpisode(scanId, viewpointId, float(heading), float(elevation))

    def getState(self):
        # 框架里常用 state = sim.getState()
        # 老接口返回 State， 新接口返回 list[State]
        states = self.sim.getState()
        return states[0] if isinstance(states, (list, tuple)) else states

    def makeAction(self, forward, right, turn):
        # 老接口常用三个浮点/整型动作；新接口要 list
        if self._has_batch_api and hasattr(self.sim, "makeActionBatch"):
            if not isinstance(forward, (list, tuple)):
                forward = [forward]
            if not isinstance(right, (list, tuple)):
                right = [right]
            if not isinstance(turn, (list, tuple)):
                turn = [turn]
            self.sim.makeActionBatch(list(forward), list(right), list(turn))
        else:
            if isinstance(forward, (list, tuple)):
                forward = forward[0]
            if isinstance(right, (list, tuple)):
                right = right[0]
            if isinstance(turn, (list, tuple)):
                turn = turn[0]
            self.sim.makeAction(forward, right, turn)

    # 有些代码直接读 sim 成员
    def __getattr__(self, name):
        return getattr(self.sim, name)
