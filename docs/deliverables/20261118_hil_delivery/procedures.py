"""Concrete operations against the shipped Unity UI, not a CLI test workflow."""

UI_PROFILES = {
    'ackermann_apple': dict(letter='A',car='Car0',vehicle='阿克曼小车',implement='机械臂',
        scene='苹果园',localization='LIVO+RTK',mode=None),
    'tracked_sprayer': dict(letter='B',car='Car3',vehicle='履带小车',implement='风送植保机',
        scene='苹果园',localization='LIVO+RTK',mode=None),
    'tracked_shredder': dict(letter='C',car='Car3',vehicle='履带小车',implement='碎枝机',
        scene='苹果园',localization='LIVO+RTK',mode=None),
    'tractor_powershift': dict(letter='D',car='Car4',vehicle='通用轮式拖拉机',implement='圆盘耙',
        scene='宽地头机具运输区',localization='NavSat',mode='动力换挡'),
    'tractor_cvt': dict(letter='E',car='Car4',vehicle='通用轮式拖拉机',implement='圆盘耙',
        scene='宽地头机具运输区',localization='NavSat',mode='CVT'),
}


def chosen(case):
    return list(UI_PROFILES) if case['profiles']=='all' else case['profiles']


def setup_actions(case):
    options=[UI_PROFILES[p] for p in chosen(case)]
    selections='；'.join(f"{p['letter']}点击{p['car']}（{p['vehicle']}），机具选“{p['implement']}”" for p in options)
    scenes='；'.join(f"{p['letter']}选“{p['scene']}”" for p in options)
    loc='；'.join(f"{p['letter']}选“{p['localization']}”" for p in options)
    modes='；'.join(f"{p['letter']}点击左侧“HIL 变速箱”下的“{p['mode']}”" for p in options if p['mode'])
    return [
        '1.1 双击桌面“农机配置与算法仿真软件”。若已在仿真配置页，先点击右上“返回车辆”，再在车辆页点击左上“返回车库”；若已在车库则直接选车。',
        '1.2 按本条工况逐个选车、装机具：'+selections+'。车库卡片左上显示Car编号；不在当前可见区域时滚动车库列表。',
        '1.3 点击车辆页顶部“Open Bag”。分别点击“雷达”“RTK”“工业相机”“imu”卡片，再点击详情区“安装”。某项已显示“卸下”时表示已安装，保留即可。',
        '1.4 在装备卡片列表内滚动，点击本工况机具卡片，核对详情名称后点击“安装”。若装有其他作业机具，先选中该机具点击“卸下”，再安装本项机具；不要卸下四类传感器。点击装备面板右上“关闭”。',
        '1.5 点击车辆页顶部“启动仿真”，进入仿真配置页；点击左侧“01 作业场景”：'+scenes+'。检查左下作业场景名称同步改变。',
        '1.6 点击左侧“02 算法配置”。依次点击几何感知“STVL”、视觉感知“关闭”、规划“Hybrid-A*”、控制“MPPI”；定位栏按'+loc+'。',
        ('1.7 '+modes+'。核对右侧“当前运行方案”的定位、规划、控制及左下场景名称。' if modes else '1.7 核对右侧“当前运行方案”：STVL、视觉关闭、FAST-LIVO2+RTK、Smac Hybrid-A*、MPPI；核对左下场景名称。'),
        '1.8 点击右下“启动HIL仿真”一次，不点击其左侧的普通“启动仿真”。等待6750固件烧录、校验和定位就绪；Gazebo打开后车辆按默认路线自动执行，不用在RViz重新打点。',
    ]


def finish_actions():
    return [
        '车辆到达终点后切回农机软件，等待状态显示“HIL任务已完成”；此时先不要关闭Gazebo。',
        '继续等待记录提示“观察已完成，请停止仿真”。5 s为仿真时间，以软件提示为准，不用现实秒表代替。',
        '点击配置页左下“停止仿真”一次，等待显示“HIL仿真已停止”及“自动记录已保存”。不要直接关闭Gazebo或拔插CAN设备代替停止。',
    ]


def record_actions(case):
    return [
        '3.1 在仿真配置页点击顶部“测试记录”，文件管理器会打开自动批次目录。双击本轮开始日期、时间对应的文件夹；跨日期运行时分别打开相应日期目录。',
        '3.2 双击“30项测试记录.txt”。在文本查看器按Ctrl+F，输入“'+case['alias']+'”并查找，核对同一行的“'+case['id']+'”及记录名称“'+case['record_title']+'”。',
        '3.3 在该条目下逐个核对本条适用工况：读取工况名称、运行编号、“通过/不通过”和实际记录摘要。共同检查项须核对全部适用工况，不能只看一项通过。',
        '3.4 本表所列数值条件由自动记录程序核对；文本摘要未展开的数值在报告§'+case['report_ref']+'列明。对照需规§'+case['clause']+'及本表预期结果，保存该记录窗口截图，命名“'+case['alias']+'_工况字母_记录.png”。',
        '3.5 本轮工况切换：关闭记录查看器后回到农机软件，点击“返回车辆”→“返回车库”，按本表第1行选择下一个工况。只有同一轮相同工况的记录可在多条用例间共用。',
    ]


def table_setup(case):
    """Keep the complete UI choices in the full-width conditions cell."""
    return [
        '1.1 在车库点击本表Car车型卡片（列表可滚动）。',
        '1.2 点“Open Bag”，选雷达、RTK、工业相机、imu各点“安装”；显示“卸下”的保留。选本表机具点“安装”，其他作业机具先“卸下”；点右上“关闭”。',
        '1.3 点车辆页“启动仿真”→“01 作业场景”→本表场景；检查高亮和左下名称。',
        '1.4 点“02 算法配置”：STVL／视觉关闭／Hybrid-A*／MPPI；定位及“HIL 变速箱”按本表，核对“当前运行方案”。',
    ]


def table_launch():
    return '2.1 点右下“启动HIL仿真”一次；等6750烧录校验、定位和反馈就绪，Gazebo中自动开始默认任务。不点相邻普通“启动仿真”，不在RViz另给目标。'


def table_records(case):
    return [
        '3.1 全程完成后切回软件，等“HIL任务已完成”和“观察已完成，请停止仿真”。5 s按仿真时间，以提示为准。',
        '3.2 点左下“停止仿真”一次，等“HIL仿真已停止”和“自动记录已保存”。',
        '3.3 点顶部“测试记录”，双击本轮日期时间文件夹，再双击“30项测试记录.txt”。',
        '3.4 按Ctrl+F查“'+case['alias']+'”，核对“'+case['id']+'”，读取每个适用工况的运行编号、结论和摘要并截图。',
        '3.5 全部适用工况均须“通过”。详细数值及比较见报告§'+case['report_ref']+'。切换工况时点“返回车辆”→“返回车库”，重复第1至3行。',
    ]


def flow_steps(profile):
    p=UI_PROFILES[profile]
    steps=[
        f'在车库点击左上编号为{p["car"]}、名称为“{p["vehicle"]}”的车型卡片，进入车辆查看页。',
        '点击顶部“Open Bag”打开装备面板。选“雷达”后点“安装”；依次对“RTK”“工业相机”“imu”执行同样操作。已安装项显示“卸下”，不再点击卸下。',
        f'将鼠标移到装备卡片列表内滚动，选中“{p["implement"]}”；核对下方详情名称，再点“安装”。如车上有其他作业机具，先选中并“卸下”。',
        '点击装备面板右上“关闭”。不要点击整个软件右上角退出按钮。',
        f'点击车辆页顶部“启动仿真”；在左侧点“01 作业场景”，再点击“{p["scene"]}”卡片。选中卡片高亮，左下显示同名场景。',
        f'点击“02 算法配置”，依次选择“STVL”、视觉“关闭”、定位“{p["localization"]}”、规划“Hybrid-A*”、控制“MPPI”。',
    ]
    if p['mode']:steps.append(f'在左侧“HIL 变速箱”区域点击“{p["mode"]}”，确认该按钮高亮；不在行驶中切换。')
    steps.extend([
        '核对右侧“当前运行方案”的五个组件与所选值一致；确认“启动HIL仿真”按钮可点击。',
        '点击右下“启动HIL仿真”一次。等待烧录进度和校验完成、定位与硬件反馈就绪；软件自动打开Gazebo并启动任务。',
    ])
    return steps


FLOW_OBSERVATIONS = {
    'ackermann_apple': '观察出发、驶向果树、停车、机械臂夹取两颗不同苹果、入盒、收臂、驶离及返程。采摘前后行驶时夹爪保持；终点截图应能看到果盒中的两颗苹果。',
    'tracked_sprayer': '观察默认1→2→3路线行驶，作业段风机与水泵联动并形成喷雾；到达终点后停止发射喷雾。截图至少包含车辆、风送植保机和作业喷雾。',
    'tracked_shredder': '观察默认1→2→3路线行驶，作业段碎枝轴旋转，到达终点后停转。本工况不要求添加木料或手动开启碎枝轴。',
    'tractor_powershift': '观察接近、第一作业行下放圆盘耙、地头抬升转弯、第二作业行下放作业、终点停车。动力换挡由默认任务自动控制，非零挡位在测试记录中查看。',
    'tractor_cvt': '观察接近、第一作业行、抬升转弯、第二作业行及停车。CVT由默认任务自动调比，传动比范围在测试记录中查看，不需要寻找手动传动比输入框。',
}

GUIDE_IMAGES = [
    ('garage.png','车库：按Car0、Car3、Car4编号选择车型'),
    ('selected-sensor.png','Open Bag装备面板：选中卡片后点击详情区“安装”，右上“关闭”返回'),
    ('tractor-harrow-selected.png','圆盘耙卡片与详情名称：在卡片列表内滚动查找机具'),
    ('apple-scenes.png','“01 作业场景”：苹果园与宽地头机具运输区的位置'),
    ('apple-retry-160700-completed-ui.png','“02 算法配置”：组件选项、启动HIL、停止仿真与测试记录入口'),
    ('cvt-selected.png','Car4配置页左侧“HIL 变速箱”：CVT或动力换挡的选择位置'),
]
