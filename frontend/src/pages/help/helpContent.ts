export interface HelpSection {
  id: string
  title: string
  content: string[]
}

export interface HelpChapter {
  id: string
  title: string
  summary: string
  sections: HelpSection[]
}

export const helpChapters: HelpChapter[] = [
  { id: 'quick-start', title: '快速开始', summary: '从零完成第一个可推理的 YOLO 模型。', sections: [
    { id: 'first-project', title: '推荐操作顺序', content: ['进入任务管理创建检测或分割任务，并定义 class。', '在数据导入中上传图片，或导入视频并创建抽帧批次。', '在数据筛选中排除模糊、重复和无效帧，然后进入原生标注。', '完成标注后发布数据集版本，创建训练，注册并发布模型，最后运行推理。'] },
    { id: 'before-start', title: '开始前检查', content: ['系统状态应显示 API 与存储目录正常。训练前确认 NVIDIA 驱动、CUDA 和 Ultralytics 环境可用。', '任务类别一旦用于正式数据集，应谨慎修改；类别顺序会影响 YOLO 标签中的 class id。'] },
  ] },
  { id: 'account-session', title: '账号与登录', summary: '登录、角色权限、会话规则和密码找回。', sections: [
    { id: 'account-login', title: '登录与会话', content: ['使用管理员分配的账号和密码登录。连续输错 10 次会锁定该账号 15 分钟，锁定期间即使密码正确也无法登录，等待到期或请超级管理员在用户管理中解锁。', '同一账号只允许一处在线：在第二台设备或第二个浏览器登录时，先登录的那一处会话立即失效并跳回登录页。这是有意的约束，多人协作请各自建账号，不要共用。', '登录状态通过 Cookie 维持，超时或会话被撤销后页面会提示重新登录；正在编辑的标注草稿不会自动保存，长时间离开前先保存。'] },
    { id: 'account-roles', title: '角色与权限', content: ['系统有两种角色。超级管理员除业务功能外还能进入「系统管理 → 用户管理」，新建、编辑、禁用、删除用户，重置密码、解锁账号并查看审计日志；普通成员只能使用数据、训练和推理功能，菜单里看不到用户管理。', '超级管理员账号不能被禁用或删除，系统始终保留至少一个可用超管，避免把自己锁在门外。'] },
    { id: 'account-management', title: '用户管理与密码重置', content: ['新建用户时由超级管理员设置初始密码，账号默认进入启用状态。首次登录后用户应自行修改密码，管理员也应在交接时提醒。', '自己改密码：登录后点右上角用户名，选「修改密码」，输入当前密码和两次新密码即可。修改成功后当前页面保持登录，其他设备上的登录立即失效。新密码至少 8 位，必须同时包含字母和数字。', '忘记密码没有自助找回入口，只能由超级管理员在用户管理中点击「重置密码」生成新密码，重置后该用户所有会话立即失效，需要用新密码重新登录。', '禁用用户会立刻作废其全部会话，被禁用的账号再次请求接口返回「账号已被禁用」；解除禁用后原密码仍然有效。删除用户不可恢复，其历史操作记录保留在审计日志中。', '审计日志记录登录成功与失败、会话被顶替、用户创建/禁用/删除、密码重置等动作，包含操作者、目标账号、时间和来源 IP，排查「谁改了什么」时先看这里。'] },
  ] },
  { id: 'ai-connections', title: 'AI 接入管理', summary: '接入自己的模型服务、选择接口类型、配置推理档位、查看模型清单、额度和调用记录。', sections: [
    { id: 'ai-what', title: '接入点是什么', content: ['接入点是一条模型服务地址，由你自己申请和付费。在「系统管理 → AI 接入」新建，填入名称、接口类型、接口地址和 API Key 后，平台可以列出该服务商提供的模型、测试连通性、实测文本与视觉能力，并在后续的图像理解功能里代表你发起调用。', '接口地址填到 /v1 这一级，例如 https://api.openai.com/v1，不要带 /models、/chat/completions 或 /messages。新建时可以选预设快速填入常见服务商的地址和接口类型，再按实际账号修改。'] },
    { id: 'ai-providers', title: '支持的接口类型', content: ['OpenAI Chat Completions 兼容：POST /v1/chat/completions，鉴权 Authorization: Bearer。覆盖 OpenAI、DeepSeek、通义千问兼容模式、智谱、Moonshot、OpenRouter、硅基流动，以及自建的 vLLM、Ollama。', 'OpenAI Responses：POST /v1/responses，图片用 input_image 数据 URI，推理用 reasoning.effort。', 'Anthropic Messages：POST /v1/messages，鉴权 x-api-key 并带 anthropic-version 头，图片用 base64 的 image 块，推理用 thinking.budget_tokens。', '网关使用其它鉴权头时（例如 api-key），在「高级：自定义鉴权头」填头名和值前缀；这不会改变请求格式，只改变鉴权方式。', '为了安全，默认要求接口地址是 https 且解析到公网地址，并禁止重定向和非标准端口。使用本机或内网模型需要管理员在服务器上通过环境变量显式放行，普通成员无法绕过。'] },
    { id: 'ai-models', title: '模型清单与视觉标记', content: ['保存接入点后点「测试」或「刷新模型」，平台会读取服务商的 /models 列表并保存。平台按模型名推断是否支持图像（例如带 vl、vision、gpt-4o、gemini 的模型），这只是启发式判断，不一定准确。', '在「模型」里可以搜索、手动改「支持图像」，并把常用模型设为默认。默认模型必须存在于当前模型清单中；删除接入点不会删除服务商那边的模型。'] },
    { id: 'ai-reasoning', title: '推理档位', content: ['不同模型的推理控制方式不同，所以档位按模型单独配置，平台不会替你猜：档位（effort）适用于 OpenAI 系，值如 minimal、low、medium、high；预算（budget）是 token 数，适用于 Anthropic 的 thinking.budget_tokens 或 OpenAI 兼容网关的 enable_thinking + thinking_budget。', '协议和模式不匹配时平台会直接拒绝，例如 Anthropic 配档位、Responses 配预算，不会静默发出请求。Anthropic 的思考预算最少 1024 tokens，平台会自动把 max_tokens 抬高到预算之上。', '每个模型可以设默认档位，实测和后续调用在不指定时使用它。修改接口地址、API Key 或接口类型会清空已实测的能力记录，因为旧结果不再对应当前配置。'] },
    { id: 'ai-probe', title: '能力实测', content: ['点操作列的「实测」会用你的 Key 真发两次请求：一句纯文本，和一张程序生成的红方块图片，让模型说出颜色。结果是实测，不是按模型名推断。', '结果分三种：通过（调用成功且回答符合预期）、存疑（调用成功但回答不符，回显会展示）、失败（报错或空内容）。每次实测都写入调用记录并计入用量。', '实测只证明这条通道可用，不代表识别精度；框准不准需要真实图片和人工核对。'] },
    { id: 'ai-quota', title: '额度与用量', content: ['每个接入点可以设置每日调用上限，0 表示不限。平台按你所在时区统计今日调用次数、Tokens 和花费；达到上限后，后续功能会拒绝继续调用并记录失败原因。', '花费不是服务商账单：只有填写了每百万 tokens 的输入/输出单价才会估算，不同币种分别累计、不会相加。OpenAI 兼容接口没有统一的余额查询方式，服务商账户余额和赠送额度请到各自控制台查看。', '「调用记录」逐条保留用途、模型、Tokens、耗时和错误码；删除接入点后历史记录仍然保留，用于核对。'] },
    { id: 'ai-privacy', title: '隐私与管理员边界', content: ['接入点和用量严格按账号隔离：每个人只能看到、修改和删除自己的接入点，接口对别人的 ID 一律返回 404。系统没有管理员总览，超级管理员也无法查看其他人的接入点、用量或调用记录。', 'API Key 使用服务端密钥加密保存，页面和接口只返回尾号；键文件默认位于数据目录的 registry 下，应随数据库一起备份，丢失后已保存的 Key 无法解密，需要重新填写。', '平台的审计日志记录登录、用户管理等操作，但不记录 API Key 明文，也不记录发往模型服务的图片内容。'] },
    { id: 'ai-scope', title: '当前边界', content: ['这一版做接入管理：三种接口类型、连接测试、模型清单、推理档位、能力实测、每日上限、用量统计和调用记录。标注页的「AI 找框」尚未开放，在它上线前，除你主动点「实测」外平台不会向任何服务商发送图片。', '图像理解会把图片发给你选定的第三方服务，涉及人脸、车牌、证件等敏感素材时，先确认来源和使用授权，并了解该服务商的数据保留政策再启用。'] },
  ] },
  { id: 'workflow', title: '完整工作流', summary: '数据导入、视频抽帧、筛选、标注、发布、训练和推理。', sections: [
    { id: 'prepare-data', title: '数据准备', content: ['图片上传会创建可筛选的帧记录。任意活动批次都可在“数据筛选”中点击“追加图片”继续补充素材，内容完全相同的图片会自动跳过。追加到视频批次的图片会记录为独立“手动上传”来源，不继承视频时间戳，也不会改变原视频帧、抽帧参数或来源分组。', '已有批次也可以点击“追加视频抽帧”继续上传视频，同样可以设置抽帧间隔、开始/结束时间和每个视频最多抽几张，参数会按视频记录在批次里。系统只处理本次上传且内容不重复的视频，新抽取图片进入待筛选状态；已有图片、筛选状态、原生标注和已经发布的数据集版本保持不变。视频文件与抽帧图片统一写入云端受管存储，页面不会保存你电脑上的本地路径。', '数据筛选用于保留有效帧、拒绝低质量帧并处理重复组。抽帧间隔越小，图片数量越多；筛选结果是标注和发布的输入。', '上传视频时可以直接设置抽帧参数：每几秒一张、从第几秒开始、到第几秒结束（都可留空）、每个视频最多抽几张。默认上传完就生成图片，也可以取消勾选，之后再在素材组里点“生成图片”。每个图片批次会在详情里记录当时用的参数，便于复现。'] },
    { id: 'annotate-release', title: '标注与发布', content: ['检测任务使用矩形框，分割任务使用多边形。先选择绘制工具，再在右侧“新建对象类别”中确认类别；创建完成后系统会自动回到选择模式并选中新对象。画布轮廓和对象列表使用一致的 #编号与类别颜色，点击任一已有对象都会进入选择模式。', '修改已有对象类别时，先选中对象，再点击“修改类别”。下拉变化只保存在本地草稿中，必须点击“保存到对象 #N”才会同步服务端；“取消修改”或 Escape 会丢弃草稿。删除入口位于选中对象卡片中，确认框会显示对象编号和类别，避免删错对象。', '审核通过后图片进入显著只读状态，可以检查对象但不能绘制、拖动、改类或删除；需要继续编辑时先点击“退回修改”。Escape 会依次取消类别草稿、SAM2/绘制草稿和对象选择。保存、删除或修改标注时系统使用 revision 防止覆盖并发修改，冲突时会刷新最新对象。', '左侧队列由服务端分页，每页 30 张；切换任务、状态、页面或图片会清空旧选择和工具草稿。队列缩略图使用服务端缓存，只有选中图片时才加载完整标注和原始图片。队列标题显示筛选后的总数，不是当前页数量；导出会读取该任务全部已审核记录，不受当前页和页面筛选影响。', '发布时“数据集名称”是面向用户的业务名称，会显示在版本列表、图片浏览和训练选择中；“导出名称”只用于标注产物归档，两者互不替代。名称相同的不同版本通过版本号区分，发布 ID 和下游引用保持稳定。回导 Roboflow 时直接选择导出的 ZIP 文件，系统上传、校验并归档；不要填写 Windows 或服务器绝对路径。数据集版本是不可变训练输入。'] },
    { id: 'train-deploy', title: '训练到推理', content: ['训练运行选择数据集版本、官方基础权重或上传的自定义 .pt、epoch、batch、图像尺寸和设备。训练结束后注册候选模型。', '候选模型通过门禁后才能正式发布。推理工作台也允许临时测试候选、阻断或单独导入的 .pt/.onnx 模型，但会明确标记“仅用于测试”，不能替代发布门禁。'] },
  ] },
  { id: 'native-annotation', title: '原生标注指南', summary: '从选择图片、绘制对象到审核发布的完整操作说明。', sections: [
    { id: 'annotation-before-start', title: '开始标注前', content: ['先在任务管理确认任务类型和类别：检测任务绘制矩形框，分割任务绘制多边形。类别英文标识、Class ID 和顺序一旦产生正式标注就不应随意调整，否则 YOLO 标签中的数字可能对应到错误类别。', '只有数据筛选中保留的图片才进入原生标注队列。新上传或追加的图片默认处于待筛选状态，需要先在数据筛选中保留，之后才会出现在标注页面。已经发布的数据集版本是不可变快照，不会因后续追加图片而自动变化。'] },
    { id: 'annotation-workbench', title: '认识标注工作台', content: ['左侧是服务端分页的图片队列，可按标注状态筛选；中央是原图和标注画布；右侧用于选择工具、查看对象列表、设置新建对象类别和编辑当前选中对象。队列总数表示筛选条件下的全部图片，不只是当前页。', '进入另一张图片、切换任务或翻页时，系统会清空上一张图片的对象选择、绘制草稿和类别修改草稿，避免把操作带到错误图片。画布轮廓、对象列表和对象编号使用一致的颜色与 #编号。'] },
    { id: 'annotation-display', title: '显示增强（亮度 / 对比度 / Gamma）', content: ['背光、欠曝或对比度过低的图片，用画布上方的「显示增强」调节亮度、对比度和 Gamma，或直接选「背光提亮」「暗部增强」预设；按住「按住查看原图」可临时切回原图对比边界。', '显示增强只作用于标注页面：不修改原图、不写进标注、不影响导出、训练和 SAM2（它们始终读取原始图片）。切换图片时设置保留，刷新页面或离开标注页后恢复默认；需要还原时点面板里的「重置」。', '增强后的画面只用于看清边界，标注坐标仍按原始图片计算，画框位置不会因为调亮而偏移。'] },
    { id: 'annotation-drawing', title: '绘制检测框和分割轮廓', content: ['检测任务：先在“新建对象类别”中确认类别，再选择矩形框工具，在目标左上角按下并拖到右下角。创建完成后系统自动切回选择模式，并选中新对象。框应完整包住目标，避免包含过多背景，也不要裁掉目标边缘。', '分割任务：先确认新建对象类别，再选择多边形工具，沿目标真实边缘依次点击，完成闭合后保存。顶点不必密集到逐像素描边，但应覆盖转角和轮廓变化；自交、多余尖角和大面积背景都会降低训练质量。绘制过程中按 Escape 可取消当前草稿。'] },
    { id: 'annotation-object-editing', title: '选择对象与修改类别', content: ['修改已有对象前，必须先在画布或对象列表中选中它，并核对右侧显示的对象 #编号和当前类别。“新建对象类别”只影响之后绘制的新对象，不会修改已存在对象。', '要改变已有对象类别，点击选中对象卡片中的“修改类别”，选择新类别后只会形成本地草稿；必须点击“保存到对象 #N”才会写入服务端。点击“取消修改”或按 Escape 会丢弃草稿。删除前确认框会再次显示对象编号和类别，确认无误后再永久删除该对象。'] },
    { id: 'annotation-sam2', title: '使用 SAM2 辅助分割', content: ['SAM2 只用于分割任务的轮廓建议，不能替代人工确认。先选择目标类别和 SAM2 模型，再用正点标出属于目标的区域；结果包含多余区域时添加负点排除。首次加载模型可能较慢，连续调整同一张图片会复用已加载模型。', '预览轮廓满意后再确认写入标注。若目标很小、边界模糊、遮挡严重或与背景相似，应改用手工多边形修正。切换图片或按 Escape 会清理未确认的 SAM2 点和预览，不会保存为对象。'] },
    { id: 'annotation-review', title: '审核通过与退回修改', content: ['完成一张图片后检查对象数量、类别、边界和遗漏目标，再将状态设为审核通过。审核通过后页面进入明显的只读状态，可以查看对象，但不能继续绘制、拖动、改类或删除。需要修正时先点击“退回修改”。没有对象的负样本收录后如需重新检查，按钮显示为“退回待标注”，图片会回到待标注队列而不是待审核。', '每次保存都携带 revision。若同一图片被另一个页面或人员先行修改，服务端会拒绝旧 revision，页面应刷新最新对象后再操作，避免后保存的人覆盖先保存的结果。不要在多个浏览器标签中同时编辑同一张图片。'] },
    { id: 'annotation-quality', title: '标注质检（只读）', content: ['标注页右上角的「质检」会扫描当前任务的全部标注，列出同类重复框（IoU ≥ 0.90）、跨类重合（IoU ≥ 0.85）、极小目标（面积 < 0.04%）、超大目标（面积 > 90%）、越界框、无效框和低置信未确认草稿（低于 0.50）。质检只读取数据，不会修改、删除或确认任何标注。', '结果按图片分组：红色是需要修复的错误，橙色是建议检查的警告。点击任意问题会直接打开那张图片并选中对应对象，修完后再点「重新扫描」即可验证是否清空。结果最多返回 500 条，修完一轮重新扫描可以继续查看。', '质检不能发现漏标：画面上有目标但完全没画框，规则扫描不到。导出前仍需要抽查漏标，质检只负责框本身的问题。'] },
    { id: 'annotation-ai-review', title: 'AI 标注复核（只读建议）', content: ['标注页工具条的「AI 复核」会把你配置的视觉模型调用一次：发送当前图片（最长边缩放到 1024 的 JPEG）和现有框的归一化坐标，返回文字建议。它不会自动画框、改类别或删除对象，所有改动仍需你手工完成。', '模型可以指出四类问题：漏标、类别错、重复框、框不贴边。能对应到现有框的建议会显示「定位」按钮，点击后直接选中那个对象；引用不到现有框的建议只保留文字，并标注被折叠的条数，不会凭空生成对象。', '每次复核计入「标注辅助」用量，受该接入点每日调用上限约束；图片只发送给你自己配置的接入点，不经过平台服务器以外的第三方。模型名、推理档位、耗时、token 和按你填写单价估算的费用都会记录在复核结果里。', 'AI 复核不能代替质检和人工：它会漏判，也可能把正确的框判错，尤其在小目标、遮挡和类别外观相近时。准确性取决于你选的模型，平台不做保证；建议先用 20–30 张已人工审核的图对比，再决定是否用于正式流程。'] },
    { id: 'annotation-appended-images', title: '追加图片后的处理', content: ['在已有批次中使用“追加图片”或“追加视频抽帧”不会修改既有图片、筛选结果和原生标注。内容完全相同的文件会自动跳过，新产生的图片进入待筛选状态。', '先回到数据筛选处理新增图片；选择保留后，它们会进入该任务的原生标注队列，状态为待标注。标注并审核新增图片后，需要发布一个新的数据集版本，训练任务才能使用这些新增数据。旧数据集版本和引用它的历史训练保持不变。'] },
    { id: 'annotation-export-release', title: '导出标注与发布数据集', content: ['导出只读取当前任务全部已审核记录，不受左侧当前页、搜索或状态筛选影响。导出前检查是否仍有待标注、待审核图片，并确认每个类别都有足够且多样的样本。', '回导 Roboflow 标注时上传 ZIP 文件，不要填写本机或服务器绝对路径。发布数据集时填写便于识别的数据集名称和新版本号；数据集名称会显示在版本列表和训练选择器中，导出名称只用于归档。发布完成后应抽查版本中的图片、标签和类别映射。'] },
    { id: 'annotation-recovery', title: '常见误操作与恢复', content: ['改错类别：若仍是未保存草稿，点击取消修改或按 Escape；若已经保存，重新选中正确的对象并再次修改类别。删错对象：对象删除无法撤销，只能重新绘制；图片被移入回收站则可在 7 天内恢复。', '无法编辑：先检查图片是否已经审核通过，必要时点击退回修改。找不到追加图片：确认它已在数据筛选中设为保留，而不是仍处于待筛选或已拒绝。类别看起来错位：停止继续标注，核对任务的 Class ID、英文标识和顺序，不要通过调整类别顺序修补已有标签。'] },
  ] },
  { id: 'pages', title: '页面使用说明', summary: '每个菜单的职责、输入、输出和常用操作。', sections: [
    { id: 'data-pages', title: '数据页面', content: ['任务管理：维护任务类型和类别。已有任务可点击操作列的铅笔按钮编辑中文显示名称；Class ID、英文标识和顺序保持锁定，避免已有 YOLO 标注发生类别错位。更多菜单提供安全删除和级联删除。', '数据导入：管理图片、视频和抽帧批次。数据筛选：查看全部帧并决定去留。原生标注：绘制、编辑和审核标注。数据集版本：按数据集分组展示，展开后是该数据集的所有版本，可查看版本中的图片并管理版本生命周期；默认收起，每页 10 个数据集。'] },
    { id: 'model-pages', title: '模型页面', content: ['训练运行：创建、观察、取消和删除训练；官方模型直接选择，自定义权重通过 .pt 文件上传。模型中心：注册制品、执行门禁、发布、归档和删除模型；详情中显示当前服务器上的 PT/ONNX 实际绝对路径、文件状态、大小和 SHA-256。', '推理工作台提供已发布、候选/阻断、导入测试模型三种来源。导入文件会复制到服务端 imported-models 受管目录，可重复使用；被推理历史引用时不能删除。上传完成前不要关闭页面。'] },
    { id: 'model-gate-comparison', title: '如何看 PT / ONNX 门禁对比', content: ['一致性门禁会在验证集均匀抽取最多 5 张图片，并对同类别目标进行一对一全局匹配，避免一个 ONNX 目标被重复用于多个 PT 目标。', '失败样本会显示对比图：红色轮廓代表 PT，青色轮廓代表 ONNX。先看目标数量和配对是否正确，再判断框 IoU、置信度差值和 Mask IoU；不要通过降低阈值来掩盖真实导出差异。'] },
    { id: 'delete-rules', title: '删除与回收站', content: ['图片可单张、当前页多选或“选择全部匹配”后移入回收站。图片和原标注保留 7 天；回收站中可恢复到原批次，也可主动永久删除。API 启动后会立即清理一次过期项，之后每 24 小时清理一次。', '永久删除只清理活动批次中的源图片、帧记录和原标注，不会改写已经发布的不可变数据集版本。普通资源删除仍保护下游依赖；级联删除属于不可恢复操作，执行前应确认影响范围。'] },
  ] },
  { id: 'models', title: '模型与训练', summary: '任务类型、基础模型、参数与制品选择。', sections: [
    { id: 'task-model', title: '选择任务与模型', content: ['detect 用于矩形框目标检测，segment 用于像素级实例轮廓。基础权重必须与任务类型兼容。', '小模型训练和推理更快，适合验证流程；更大模型通常需要更多显存和更长训练时间。'] },
    { id: 'training-params', title: '训练参数', content: ['epoch 决定完整遍历数据集的次数；batch 受显存限制；image size 越大越有利于小目标，但训练成本更高。新建训练默认使用 CPU，官方基础模型必须主动选择；确认服务器 GPU 可用后才能切换到 CUDA 0。', '类别别名是可选的模型展示名称。例如 `emergency-stop-sign` 可设置为“急停标识”。别名会写入训练配置并成为模型和推理结果的类别名称，但不会修改原数据集标签数字、Class ID 或类别顺序；内部实验可全部留空。', '首次训练建议使用保守 batch，并先跑少量 epoch 验证数据、类别和输出目录是否正确。'] },
  ] },
  { id: 'data', title: '数据与标注规范', summary: '图片、视频、类别和 YOLO 标签的质量要求。', sections: [
    { id: 'media', title: '媒体要求', content: ['优先使用清晰、曝光稳定且覆盖真实场景变化的图片。训练集不应大量包含相邻近似视频帧。', '视频抽帧后先做重复检测和人工筛选，避免训练集、验证集出现高度相似画面导致指标虚高。'] },
    { id: 'classes', title: '类别规范', content: ['类别名称应稳定、互斥且可由标注人员一致判断。避免同时使用含义重叠的上位类和下位类。', 'class id 从 0 开始并依赖类别顺序。数据集发布后，类别映射会随版本固定。'] },
  ] },
  { id: 'troubleshooting', title: '故障排查', summary: '删除失败、请求失败、训练失败和数据为空的处理方式。', sections: [
    { id: 'request-errors', title: '页面无响应或请求失败', content: ['先查看系统状态。开发环境页面通过同源 /api 代理访问后端，若出现 Failed to fetch，应确认前端与 API 进程都在运行。', '修改 Vite 代理配置后必须完全重启前端开发服务，浏览器刷新不能重新加载代理配置。'] },
    { id: 'delete-errors', title: '删除失败', content: ['HTTP 409 表示资源仍被下游引用，不是按钮失效。按提示先删除下游资源，或在明确影响后使用级联删除。', '永久删除会清理 D:\\YOLO_DATA 下对应制品，操作不可恢复。'] },
    { id: 'training-errors', title: '训练失败', content: ['检查数据集 YAML、图片与标签路径、类别数量、基础权重任务类型和 GPU 显存。', '中断运行可刷新状态并查看日志；平台保留运行目录和状态，便于恢复或重新创建训练。'] },
  ] },
  { id: 'deployment', title: '部署与运维', summary: '本地运行、存储、备份和后续云端部署接口。', sections: [
    { id: 'bounded-training', title: 'CPU 安全模式与资源保底', content: ['无 GPU 云服务器默认启用 CPU 安全模式：检测任务默认 Batch 2、上限 4；分割任务默认 Batch 1、上限 1；图像尺寸默认 320、上限 640；训练 worker 为 0，CPU 线程数为 4。超过上限的请求会在创建训练记录前被拒绝。', 'API 容器默认使用 API_MEMORY_LIMIT=10g、API_CPU_LIMIT=6、API_SHM_SIZE=2gb、API_PIDS_LIMIT=256。资源耗尽导致进程退出时，训练任务会显示容器内存或进程资源达到限制，而不是拖垮整台服务器。', '训练开始前会先清理可再生成缓存和过期暂存文件，再检查是否同时保留至少 8 GiB 和 10% 可用磁盘；仍建议保持 10-12 GiB 以上。数据库、数据集和模型权重不会被自动清理。', '训练页面的“释放训练资源”用于手动清理缩略图、过期上传暂存和训练临时文件，并回收当前 API 进程的 Python/CUDA 可释放缓存。活动训练或推理期间不可执行。数据库及备份、视频、抽帧、标注、数据集版本、模型权重和正式训练结果始终保留。', 'Windows 会显示剩余提交内存、物理内存和 LeASPac 占用；Linux 云端会显示容器内存。平台不会自动结束 LeASPac、LenovoServiceAS 或其他系统进程。'] },
    { id: 'recycle-storage', title: '回收站与对象存储边界', content: ['回收站元数据保存在现有 SQLite，图片仍位于 /data。过期清理由 API 内的轻量线程执行，不需要 Redis 或 Celery；当前部署必须保持单 API 实例、单 worker，多实例互斥尚未实现。', '文件读写已通过本地对象存储接口隔离，并预留 storage_provider 与 storage_key。未来接入阿里云 OSS 时应实现同一 put/open/exists/delete/size 契约，并将 SQLite 迁移到 PostgreSQL 后再扩展多实例；当前版本不会自动把历史文件上传到 OSS。'] },
    { id: 'package-update', title: '部署包一键安全更新', content: ['旧版本首次升级执行：tar -xOf /tmp/yolo-model-factory-deploy.tar.gz yolo_model_factory/docker/update-from-package.sh | sh -s -- /tmp/yolo-model-factory-deploy.tar.gz。它直接读取包内脚本，不需要先覆盖线上源码；首次成功后也可运行 sh /opt/yolo_model_factory/docker/update-from-package.sh /tmp/yolo-model-factory-deploy.tar.gz。', '脚本会在临时目录校验并构建，复用线上 .env，自动备份 SQLite，健康检查成功后才切换源码。更新包不会替换 DATA_DIR、MODEL_DIR、/data、/models 或线上 factory.db。失败时保留原源码并由 deploy.sh 回滚旧镜像；成功后旧源码目录也会作为带时间戳的备份保留。'] },
    { id: 'local', title: '本地部署', content: ['前端默认运行在 127.0.0.1:53257，API 默认运行在 127.0.0.1:8000，浏览器统一通过 /api 访问。', '默认存储根目录为 D:\\YOLO_DATA。备份时应同时保存数据库、配置、数据集版本和模型制品。'] },
    { id: 'cloud-requirements', title: '云服务器要求', content: ['完整功能推荐 Ubuntu 22.04、8 核 CPU、32 GB 内存、100 GB 系统盘，并为 /srv/yolo-factory/data 单独准备容量大于现有 D:\\YOLO_DATA 两倍的数据盘。无 GPU 也能运行数据管理、CPU 训练、ONNX/CPU 推理和 SAM2，但训练与分割速度会明显降低。', '低配机器（2 核、2 GB 内存及以下）主要当数据入口：登录、上传图片、筛选、标注和审核可用。推理只开 ONNX（CPU）：实测单张 640 图片约 1.2 秒推理、总耗时约 1.9 秒；PT 推理需要 GPU，没有 GPU 时接口直接返回「当前服务器没有可用的 CUDA 设备」，不要强行改 CPU，torch CPU 会撑爆容器内存把服务打挂。SAM2 自动分割、训练和长视频抽帧同样不要在低配上跑，抽帧请在本地做好再传图片。', '有 NVIDIA GPU 时显存建议至少 8 GB，并安装驱动、Docker Engine、Docker Compose 插件和 NVIDIA Container Toolkit。执行 nvidia-smi 与 docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi，两个命令都成功后再启用 GPU 编排。'] },
    { id: 'cloud-security', title: '安全边界', content: ['当前版本已具备登录、超级管理员/成员两种角色和会话管理，但仍是单租户系统：所有成员看到同一批任务、数据集和模型，没有按项目隔离。对外分享前请为每个人单独建账号，不要共用账号——同一账号第二次登录会顶掉前一处会话。', '公网部署的最低要求：启用 HTTPS 并让 HTTP 跳转，使用长随机密码而不是初始默认密码，安全组只放行 22、80、443，并确认首次登录后已修改管理员密码。缺少 HTTPS 时密码和会话 Cookie 会在链路上明文传输。', '数据库仍是 SQLite，进程内重任务锁和本地子进程恢复要求 API 保持单实例、单 worker。不要通过增加容器副本扩容；需要多副本时应先迁移 PostgreSQL、任务队列和对象存储。', '备份、日志和标注数据都落在服务器的数据目录里，云主机控制台、快照和备份服务同样能读到这些内容；涉及人脸、车牌等敏感素材时，先确认数据来源与使用授权。'] },
    { id: 'compose', title: 'Docker Compose 部署', content: ['宿主机创建 /srv/yolo-factory/data 和 /srv/yolo-factory/models，将项目放在 /opt/yolo-model-factory，并从 .env.docker.example 生成 .env。DATA_DIR 指向数据目录，MODEL_DIR 指向权重目录，WEB_PORT 控制访问端口。', '无 GPU 主机执行 docker compose build 和 docker compose up -d；训练任务选择 cpu，推理选择 ONNX / CPU。有 GPU 主机执行 docker compose -f compose.yaml -f compose.gpu.yaml up -d --build，额外编排文件才会申请 NVIDIA 设备。', '使用 docker compose ps 查看健康状态，docker compose logs -f api 查看 API、训练和推理启动错误。浏览器只访问 Web 端口，Nginx 会同源代理 /api。'] },
    { id: 'cloud-upload', title: '云端文件上传', content: ['云端浏览器无法把 C:\\、D:\\ 或 macOS 本地路径交给容器读取。图片、视频、标注 ZIP、推理素材和自定义 .pt 都必须使用页面的浏览器上传控件。', 'Nginx 当前允许最大 20 GB 请求并关闭请求缓冲；超大视频仍受带宽、浏览器、云负载均衡超时和磁盘剩余空间限制。高级服务器目录接口只允许 /data/imports 下的文件。'] },
    { id: 'cicd', title: 'CI/CD 一键 Docker 部署', content: ['仓库包含 .github/workflows/deploy.yml。配置 GitHub Environment production，并添加 DEPLOY_HOST、DEPLOY_USER、DEPLOY_SSH_KEY 三个 Secrets；私钥不得写入仓库。推送 main 或手动运行 workflow_dispatch 后，会先运行后端测试、前端测试和构建，再上传源码并通过 SSH 部署。', '服务器端 docker/deploy.sh 使用提交 SHA 构建独立镜像标签，切换前备份 factory.db，启动后检查 /api/health；健康检查失败会 rollback 到旧镜像。首次启用前必须保留 /opt/yolo_model_factory/.env。Gitee 流水线也可通过 SSH 调用同一脚本。'] },
    { id: 'migration', title: 'Windows 历史数据迁移', content: ['先停止本机 API，完整备份 D:\\YOLO_DATA，然后用 robocopy、压缩包或 rsync 将内容复制到云端 /srv/yolo-factory/data。迁移期间禁止本机和云端同时写入数据库。', '首次启动 API 前执行 docker compose run --rm api yolo-factory migrate-storage-paths --database /data/registry/factory.db --old-root "D:\\YOLO_DATA" --new-root /data。默认是 dry-run，只报告待更新、缺失和存储根目录外路径。确认报告后追加 --apply；工具会先创建数据库时间戳备份，再在事务中转换路径。', 'D:\\videoTmp 等存储根目录外路径不会自动改写，必须先把对应文件复制到 /data/imports，再人工重新导入或创建推理。迁移完成后再次运行 dry-run，待更新数应为 0。'] },
    { id: 'backup-restore', title: '备份恢复与升级', content: ['备份恢复必须同时覆盖 /data、/data/task-configs 和 /models。备份前执行 docker compose stop api，复制数据后再启动，避免 SQLite、WAL 和制品文件处于不一致状态。', '日常升级优先使用 CI/CD 或在服务器执行 ./docker/deploy.sh <镜像标签>。脚本自动做数据库快照和健康回滚，但不能代替定期完整数据备份；不要只恢复 factory.db 而遗漏对应制品。'] },
    { id: 'cloud-troubleshooting', title: '容器故障排查', content: ['GPU 不可见时在宿主机和 API 容器内分别运行 nvidia-smi，并检查 Compose 的 GPU 设备声明和 NVIDIA Container Toolkit。出现 CUDA out of memory 时减小 batch 或 image size。', 'Permission denied 表示 /data 或 /models 的宿主目录权限不允许容器用户访问；No space left on device 要同时检查数据盘、Docker 镜像层和训练临时目录。', '页面 502 或健康检查失败时查看 docker compose logs api；大视频上传出现 413 或超时时检查 Nginx client_max_body_size、proxy_read_timeout 和云负载均衡超时。记录仍显示 Windows 路径时重新运行迁移 dry-run 并处理外部路径报告。'] },
  ] },
  { id: 'training-quality', title: '训练质量与失败恢复', summary: '预设、诊断、独立测试和质量结论。', sections: [
    { id: 'training-presets', title: '训练方案', content: ['流程验证：10 Epoch、320px、Batch 1，只用于验证数据到模型的完整流程。CPU 均衡训练：150 Epoch，检测 Batch 2、分割 Batch 1，并启用保守增强与早停。GPU 高质量训练：200 Epoch、Batch 8，需要 CUDA。自定义参数仍受服务器资源上限约束。'] },
    { id: 'failure-recovery', title: '训练失败与恢复', content: ['resource_limit 表示进程被外部强制终止，通常与内存或容器资源限制有关，但不等于已确认 OOM。disk_full、device_unavailable、base_model_unavailable、dataset_invalid 和 dependency_import 需要先解决对应前置问题。', '失败详情会显示最后成功 Epoch、真实指标、保留产物和技术诊断。安全重试会创建参数更保守的子任务；评估已有最佳权重只运行独立测试，不会继续优化器状态或修改原失败任务。'] },
    { id: 'quality-verdicts', title: '如何理解模型质量', content: ['Precision 表示模型报出的结果中有多少正确；Recall 表示真实目标中有多少被找到。mAP50 是宽松综合精度，mAP50-95 是更严格、更适合作为质量判断的综合精度。', 'validation 用于训练过程选参，test 是训练完成后只评估一次的独立证据。少于 30 张测试图片或任一类别少于 10 个测试实例时，系统只能给出“证据不足”，不会因为 mAP 偶然很高就建议发布。当前阈值是初始工程建议，不等同于所有业务的验收标准。'] },
  ] },
  { id: 'glossary', title: '术语表', summary: '平台内核心对象和状态的统一定义。', sections: [
    { id: 'terms', title: '核心术语', content: ['任务：任务类型与类别定义。数据来源：上传图片或导入视频。抽帧批次：一次视频抽帧配置及其结果。', '数据集版本：不可变的训练输入。训练运行：一次可追踪训练过程。候选模型：尚未发布的训练制品。已发布模型：通过门禁、可用于推理的模型。'] },
  ] },
]

export interface HelpSearchHit {
  chapter: HelpChapter
  matchedSections: HelpSection[]
}

export function searchHelpHits(query: string): HelpSearchHit[] {
  const keyword = query.trim().toLocaleLowerCase()
  if (!keyword) return helpChapters.map((chapter) => ({ chapter, matchedSections: chapter.sections }))
  const hits: HelpSearchHit[] = []
  for (const chapter of helpChapters) {
    const matchedSections = chapter.sections.filter((section) =>
      [section.title, ...section.content].some((text) => text.toLocaleLowerCase().includes(keyword)),
    )
    const chapterMatched = [chapter.title, chapter.summary].some((text) => text.toLocaleLowerCase().includes(keyword))
    if (chapterMatched || matchedSections.length > 0) {
      hits.push({ chapter, matchedSections })
    }
  }
  return hits
}

export function searchHelp(query: string): HelpChapter[] {
  return searchHelpHits(query).map((hit) => hit.chapter)
}
