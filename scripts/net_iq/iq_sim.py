"""Input-queued + virtual channels + iSLIP + credit 反压的 NoC 模拟器。

对齐 BookSim 2.0 的 ``iq`` 路由器（依据 iq_router.cpp / vc.cpp /
buffer_state.hpp / allocators/islip.cpp）：

    num_vcs            16
    vc_buf_size        8 flits
    vc_allocator       islip
    sw_allocator       islip
    routing_delay      1
    vc_alloc_delay     1
    sw_alloc_delay     1
    st_final_delay     1
    link latency       1
    → 头 flit 每跳 5 周期（routing→vc_alloc→sw_alloc→st→link 各 1），
      body flit 每跳 3 周期（sw_alloc→st→link）

流水线（对应 IQRouter::_InternalStep）
-----------------------------------
头 flit : routing → vc_alloc → sw_alloc → switch_traversal → link
body flit: 直接         → sw_alloc → switch_traversal → link

VC 状态机（对应 vc.cpp 的 idle/routing/vc_alloc/active）
-------------------------------------------------------
    idle      : 空闲，可被新 packet 占用
    routing   : 头 flit 正在算路由
    vc_alloc  : 头 flit 正在向下游申请 VC
    active    : 已分配输出端口和下游 VC，body flit 跟随

两层 credit（对应 buffer_state.hpp）
-----------------------------------
    1. slot credit : 下游 VC 能装几个 flit（vc_depth 上限）
    2. VC 占用     : 下游 VC 只能被一个 packet 独占（owner 字段），
                     头 flit 预留，尾 flit 释放

flit 带 vc 字段
---------------
flit = (mid, hop, L, fidx, vc)。vc 是它在**当前节点**占用的 VC 号；
过 crossbar 时改写成上游 VA 分配的下游 VC 号。因此 VC 号逐跳变化，
与 BookSim 的 ``f->vc = match_vc`` 一致。

flit_hops 与微架构无关
-----------------------
flit_hops = Σ(路径长度 × 消息长度)，只由拓扑和 placement 决定。
本模拟器给出与 BookSim 同级的延迟和阻塞，并证明 OQ 版丢包造成的低估。
"""

from collections import deque, defaultdict


PORT_N, PORT_S, PORT_E, PORT_W, PORT_LOCAL = 0, 1, 2, 3, 4
_REVERSE = {PORT_N: PORT_S, PORT_S: PORT_N,
            PORT_E: PORT_W, PORT_W: PORT_E,
            PORT_LOCAL: PORT_LOCAL}

# 流水线级
STAGE_RC = 0
STAGE_VA = 1
STAGE_SA = 2
STAGE_ST = 3

# VC 状态
S_IDLE = 0
S_ROUTING = 1
S_VC_ALLOC = 2
S_ACTIVE = 3


def msg_len_flits(header_len, n_end=1, n_payload=1, header_in_payload=False):
    """消息总长（flits）。

    默认对齐 BookSim 的写法：end 信号 + 数据 + header 地址数，分开计数。

    ``header_in_payload=True`` 表示整个包塞进一个 flit。这符合本项目的实际：一个
    hidden-2 脉冲要传的信息是目标核地址 6 bit + 源神经元 ID 8 bit + 脉冲 1 bit
    = 15 bit，一个 32-bit flit 装得下，没有必要拆成两个。仿真器默认的两个 flit
    是流水线建模的偏好（头 flit 做路由、body flit 跟随），不是硬件约束。
    """
    if header_in_payload:
        return max(n_end + n_payload, 1)
    return n_end + n_payload + max(header_len, 0)


def islip(requests, n_in, n_out, grant_ptr, accept_ptr, iters=1):
    """iSLIP 仲裁（对齐 allocators/islip.cpp）。

    与 BookSim 的一致点：
    - 指针只在**第一次迭代**更新（源码注释 "Only update pointers if accepted
      during the 1st iteration"）
    - 默认迭代次数为 1（BookSim 配置 ``alloc_iters = 1``）

    性能注记：只把「真正有请求的输入」放进匹配集合，并对 granted 建反向索引。
    语义与全量遍历完全相同，但在稀疏请求下快一个数量级。
    """
    # 快速路径：没有任何请求
    active_in = [i for i in range(n_in) if requests[i]]
    if not active_in:
        return []

    unmatched_in = set(active_in)
    unmatched_out = set(range(n_out))
    matches = []

    for it in range(iters):
        if not unmatched_in or not unmatched_out:
            break

        # Grant phase：每个输出在其请求者中 round-robin 选一个
        granted = {}
        for out in unmatched_out:
            reqs = [i for i in unmatched_in if out in requests[i]]
            if not reqs:
                continue
            start = grant_ptr[out]
            for k in range(n_in):
                cand = (start + k) % n_in
                if cand in reqs:
                    granted[out] = cand
                    break

        if not granted:
            break

        # Accept phase：建 in -> [outs] 反向索引，避免逐个输入扫 granted
        in_to_outs = {}
        for out, inp in granted.items():
            if out in unmatched_out:
                in_to_outs.setdefault(inp, []).append(out)

        accepted = {}
        for inp in unmatched_in:
            outs = in_to_outs.get(inp)
            if not outs:
                continue
            start = accept_ptr[inp]
            pick = None
            for k in range(n_out):
                cand = (start + k) % n_out
                if cand in outs:
                    pick = cand
                    break
            if pick is None:
                pick = outs[0]
            accepted[inp] = pick

        if not accepted:
            break

        for inp, out in accepted.items():
            matches.append((inp, out))
            unmatched_in.discard(inp)
            unmatched_out.discard(out)
            if it == 0:
                grant_ptr[out] = (inp + 1) % n_in
                accept_ptr[inp] = (out + 1) % n_out

    return matches


class _VC:
    """一个输入 VC 的状态（对齐 vc.cpp）。"""

    __slots__ = ("buf", "state", "out_port", "out_vc", "owner")

    def __init__(self):
        self.buf = deque()       # (mid, hop, L, fidx, vc)
        self.state = S_IDLE
        self.out_port = -1
        self.out_vc = -1
        self.owner = -1


class _Core:
    """一个节点的路由器（对齐 iq_router.cpp）。"""

    __slots__ = ("vc", "stage", "grant_ptr", "accept_ptr")

    def __init__(self, n_ports, n_vc):
        self.vc = [[_VC() for _ in range(n_vc)] for _ in range(n_ports)]
        self.stage = [[], [], [], []]          # RC/VA/SA/ST 各一个 (ip, vc) 列表
        self.grant_ptr = [0] * n_ports
        self.accept_ptr = [0] * (n_ports * n_vc)


def _pick_free_vc(core, n_vc):
    """返回第一个空闲（owner == -1 且 buffer 未满）的 VC 号，没有则 -1。"""
    for vc in range(n_vc):
        if core.vc[0][vc].owner < 0:
            return vc
    return -1


def simulate_network_iq(messages, n_nodes, topo,
                        n_ports=5, n_vc=16, vc_depth=8,
                        alloc_iters=1,
                        n_end=1, n_payload=1,
                        header_in_payload=False,
                        max_cycles=None,
                        record_occupancy=False,
                        idle_patience=200000):
    """input-queued + VC + iSLIP + credit 的逐周期模拟（BookSim iq 同级）。

    header_in_payload=True 让每条消息占 1 个 flit 而不是 1 + len(header)。
    """
    n_msg = len(messages)
    if n_msg == 0:
        return {"per_message": [], "n_dropped": 0, "n_blocked": 0,
                "total_hops": 0, "total_flit_hops": 0,
                "peak_occ": 0, "occupancy": None, "cycles": 0}

    lens = [msg_len_flits(len(m["header"]), n_end, n_payload, header_in_payload)
            for m in messages]
    paths = [m["path"] for m in messages]
    start_t = [m["t"] for m in messages]
    msg_hops = [len(p) - 1 for p in paths]

    cores = [_Core(n_ports, n_vc) for _ in range(n_nodes)]

    order = sorted(range(n_msg), key=lambda i: (start_t[i], i))
    next_inject = 0
    active_inject = []
    injected = [0] * n_msg
    # 每条消息的源端 VC（注入时选一次，之后该消息所有 flit 从源注入都走这个 VC）
    src_vc = [-1] * n_msg

    done_flits = [0] * n_msg
    finish_cycle = [None] * n_msg

    # pending 按「到达周期」分桶：每周期只处理当前桶，避免每周期全表扫描。
    # 桶里元素：(node, in_port, mid, hop, L, fidx, vc)
    pending = defaultdict(list)

    # 预计算每条消息每个 hop 的输出端口与下游输入端口，
    # 避免运行时反复调用 topo.out_port（profile 显示这占了 3%+）。
    msg_out = []
    msg_in = []
    for i in range(n_msg):
        p = paths[i]
        outs = [topo.out_port(p[h], p[h + 1]) for h in range(len(p) - 1)]
        msg_out.append(outs)
        msg_in.append([_REVERSE[o] for o in outs])

    index = [(ip, vc) for ip in range(n_ports) for vc in range(n_vc)]
    n_idx = n_ports * n_vc

    peak = 0
    occupancy = [0] * n_nodes if record_occupancy else None

    t_last = max(start_t) if n_msg else 0
    if max_cycles is None:
        total_fh = sum(msg_hops[i] * lens[i] for i in range(n_msg))
        service = max(1, n_nodes * n_ports)
        max_cycles = int(t_last + 60 * (total_fh / service) + 100_000)

    cycle = 0
    idle = 0
    while cycle < max_cycles:
        progressed = False
        # (node, in_port, vc) injected during *this* cycle.  Those may not be
        # routed until the next cycle, which is what makes the head-flit latency
        # 5 cycles per hop (routing 1 + vc_alloc 1 + sw_alloc 1 + st 1 + link 1)
        # instead of 4.  Folding injection into the routing stage would be a
        # simulation artefact: real routers still spend one cycle on the routing
        # lookup even when the path is known ahead of time.
        fresh_rc = set()

        # ---------- 1. 注入 ----------
        while next_inject < n_msg and start_t[order[next_inject]] <= cycle:
            mid = order[next_inject]
            next_inject += 1
            if msg_hops[mid] <= 0:
                finish_cycle[mid] = cycle
                progressed = True
            else:
                active_inject.append(mid)
                progressed = True

        still = []
        for mid in active_inject:
            if injected[mid] >= lens[mid]:
                continue
            src = paths[mid][0]
            if src_vc[mid] < 0:
                for v in range(n_vc):
                    if cores[src].vc[PORT_LOCAL][v].owner < 0:
                        src_vc[mid] = v
                        break
                if src_vc[mid] < 0:
                    still.append(mid)
                    continue
            vc = src_vc[mid]
            v = cores[src].vc[PORT_LOCAL][vc]
            if len(v.buf) >= vc_depth:
                still.append(mid)
                continue
            fidx = injected[mid]
            v.buf.append((mid, 0, lens[mid], fidx, vc))
            if fidx == 0:
                v.state = S_ROUTING
                v.owner = mid
                cores[src].stage[STAGE_RC].append((PORT_LOCAL, vc))
                fresh_rc.add((src, PORT_LOCAL, vc))
            elif v.state == S_ACTIVE and len(v.buf) == 1:
                # 头 flit 已从源节点发出，body 是队头，进 switch 分配
                cores[src].stage[STAGE_SA].append((PORT_LOCAL, vc))
            # 否则 body flit 在 buffer 等，由头 flit 的 ST 移出触发
            injected[mid] += 1
            progressed = True
            if injected[mid] < lens[mid]:
                still.append(mid)
        active_inject = still

        # ---------- 2. link 到期 → 下游 in_q（或终点直接 eject）----------
        # 只处理本周期到期的桶，不再全表扫描
        for item in pending.pop(cycle, ()):
            node, in_port, mid, hop, L, fidx, vc = item
            path = paths[mid]
            if hop >= len(path) - 1:
                # 到达终点：直接 eject。只有尾 flit 才释放 VC 的占用，
                # 因为 body flit 还在路上，同一 VC 必须保持被该消息占用。
                done_flits[mid] += 1
                ev = cores[node].vc[in_port][vc]
                if fidx == L - 1:
                    finish_cycle[mid] = cycle
                    ev.owner = -1
                    ev.state = S_IDLE
                progressed = True
                continue
            v = cores[node].vc[in_port][vc]
            if len(v.buf) >= vc_depth:
                pending[cycle + 1].append(item)      # 下游满，推到下一周期
                continue
            v.buf.append((mid, hop, L, fidx, vc))
            if fidx == 0:
                v.state = S_ROUTING
                cores[node].stage[STAGE_RC].append((in_port, vc))
                # arrived this cycle -> routing is next cycle (routing_delay=1)
                fresh_rc.add((node, in_port, vc))
            elif v.state == S_ACTIVE and len(v.buf) == 1:
                # 头 flit 已离开（buffer 只剩刚到的 body），它是队头，进 switch 分配。
                # 若头 flit 还在队头（len>1），body 等头 flit 的 ST 移出触发，避免重复进 SA。
                cores[node].stage[STAGE_SA].append((in_port, vc))
            progressed = True

        # ---------- 3. 流水线推进（每周期每 flit 前进一级）----------
        for node in range(n_nodes):
            c = cores[node]
            to_sa = []      # 本周期 ST 移出后要进 SA 的 (ip, vc)，下一周期处理

            # 3a. ST：过 crossbar，发出到 link
            next_st = []
            for ip, vc in list(c.stage[STAGE_ST]):
                v = c.vc[ip][vc]
                if not v.buf:
                    continue
                mid, hop, L, fidx, flit_vc = v.buf[0]
                path = paths[mid]
                if hop >= len(path) - 1:
                    # 到达终点
                    v.buf.popleft()
                    done_flits[mid] += 1
                    if fidx == L - 1:
                        finish_cycle[mid] = cycle
                        v.state = S_IDLE
                        v.owner = -1
                    progressed = True
                    continue
                nxt = path[hop + 1]
                in_port_down = msg_in[mid][hop]     # 预计算，免去 _REVERSE[out_port]
                dst_vc = v.out_vc
                dst_v = cores[nxt].vc[in_port_down][dst_vc]
                if len(dst_v.buf) >= vc_depth:
                    next_st.append((ip, vc))   # 下游 slot 满，保留在本级
                    continue
                v.buf.popleft()
                # 过 crossbar：flit 的 vc 改写成下游 VC 号
                pending[cycle + 1].append(
                    (nxt, in_port_down, mid, hop + 1, L, fidx, dst_vc))
                if fidx == L - 1:
                    # 尾 flit 离开，释放本 VC
                    v.state = S_IDLE
                    v.owner = -1
                elif v.buf:
                    # 下一个 body flit 进 SA（下一周期处理）
                    to_sa.append((ip, vc))
                progressed = True
            c.stage[STAGE_ST] = next_st

            # 3b. SA：switch 分配（iSLIP）。无请求时整段跳过（性能关键）
            if c.stage[STAGE_SA]:
                requests = [[] for _ in range(n_idx)]
                for ip, vc in c.stage[STAGE_SA]:
                    v = c.vc[ip][vc]
                    if not v.buf:
                        continue
                    mid, hop, L, fidx, flit_vc = v.buf[0]
                    path = paths[mid]
                    if hop >= len(path) - 1:
                        out = PORT_LOCAL
                    else:
                        out = v.out_port
                    requests[ip * n_vc + vc] = [out]
                matches = islip(requests, n_idx, n_ports,
                                c.grant_ptr, c.accept_ptr, iters=alloc_iters)
                granted = {idx for idx, _ in matches}
                next_sa = []
                for ip, vc in c.stage[STAGE_SA]:
                    if (ip * n_vc + vc) in granted:
                        c.stage[STAGE_ST].append((ip, vc))
                    else:
                        next_sa.append((ip, vc))
                c.stage[STAGE_SA] = next_sa
            # ST 移出触发的 body flit 加入，下一周期才处理
            if to_sa:
                c.stage[STAGE_SA].extend(to_sa)

            # 3c. VA：vc 分配（头 flit 找下游空闲 VC）
            next_va = []
            for ip, vc in c.stage[STAGE_VA]:
                v = c.vc[ip][vc]
                if not v.buf:
                    continue
                mid, hop, L, fidx, flit_vc = v.buf[0]
                path = paths[mid]
                if hop >= len(path) - 1:
                    v.out_port = PORT_LOCAL
                    v.out_vc = vc
                    v.state = S_ACTIVE
                    c.stage[STAGE_SA].append((ip, vc))
                    progressed = True
                    continue
                out_port = msg_out[mid][hop]        # 预计算
                nxt = path[hop + 1]
                in_port_down = msg_in[mid][hop]
                chosen = -1
                for dv in range(n_vc):
                    dst_v = cores[nxt].vc[in_port_down][dv]
                    if dst_v.owner < 0 and len(dst_v.buf) < vc_depth:
                        chosen = dv
                        break
                if chosen < 0:
                    next_va.append((ip, vc))
                    continue
                v.out_port = out_port
                v.out_vc = chosen
                v.state = S_ACTIVE
                # 预留下游 VC
                cores[nxt].vc[in_port_down][chosen].owner = mid
                c.stage[STAGE_SA].append((ip, vc))
                progressed = True
            c.stage[STAGE_VA] = next_va

            # 3d. RC：routing（预计算 path，1 周期完成）
            next_rc = []
            for ip, vc in c.stage[STAGE_RC]:
                if (node, ip, vc) in fresh_rc:
                    # injected this cycle -> routing happens next cycle
                    next_rc.append((ip, vc))
                    continue
                v = c.vc[ip][vc]
                if v.state == S_ROUTING:
                    v.state = S_VC_ALLOC
                    c.stage[STAGE_VA].append((ip, vc))
                    progressed = True
            c.stage[STAGE_RC] = next_rc

            if record_occupancy:
                occ = sum(len(c.vc[ip][vv].buf)
                          for ip in range(n_ports) for vv in range(n_vc))
                occupancy[node] = occ
                if occ > peak:
                    peak = occ

        if all(f is not None for f in finish_cycle):
            break

        if progressed:
            idle = 0
        else:
            idle += 1
            if idle > idle_patience:
                break
        cycle += 1

    per_message = []
    total_hops = 0
    total_fh = 0
    blocked = 0
    for i in range(n_msg):
        f = finish_cycle[i]
        if f is None:
            blocked += 1
            per_message.append({"arrival": None, "t0": start_t[i],
                                "delay": None, "hops": msg_hops[i],
                                "completed": False, "flits": lens[i]})
            continue
        per_message.append({"arrival": f, "t0": start_t[i],
                            "delay": f - start_t[i], "hops": msg_hops[i],
                            "completed": True, "flits": lens[i]})
        total_hops += msg_hops[i]
        total_fh += msg_hops[i] * lens[i]

    return {
        "per_message": per_message,
        "n_dropped": 0,
        "n_blocked": blocked,
        "total_hops": total_hops,
        "total_flit_hops": total_fh,
        "peak_occ": peak,
        "occupancy": occupancy,
        "cycles": cycle,
    }
