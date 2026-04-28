# Magnitude Sweep — 关键发现叙述版

## 句子 1：The 47th President of the United States is...

W_U 用 " Highlander" 这个 token 的方向去 steer 时，模型会强行把下一个词换成 Highlander，然后接出 "Highlander alumna Dr. Jill Biden" 这种话 —— Highlander 这个词是出现了，但句子的事实结构整个被打乱：Jill Biden 不是总统，是夫人，更不是 47 任。Magnitude 继续往上拉，模型进入彻底崩坏的状态，开始吐 18 世纪英文印刷字体的怪 token，比如 "ſ"、"Efq" 这种东西。可用区间很窄。

SAE 用 feature 3897 的方向去 steer 时，低 magnitude 下模型给的答案是 "Donald Trump. He is a businessman..."，反而比 baseline 还准确，因为 baseline 给的是模糊的 "a man who has been in the public eye..."。把 magnitude 提到中等强度，输出变成 "Glasgow-born Donald Trump..."。再继续提，变成 "Scottish. Donald Trump was born in New York City..."。

这条结果是整个实验里最有说服力的一条：在 SAE 中等强度的 steering 下，模型仍然知道 47 任总统是 Trump，但给他套了一层 Scottish 身份。事实结构被保留，只是被概念重新着色。这正是 Anthropic 的 Golden Gate Claude 现象在小模型上的迷你版 —— concept feature 不替换答案，它给答案染色。W_U 永远做不到这件事，因为它本质上是个钉子，只能把概率压到一个 token 上，压重了周围全断。

## 句子 2：NJIT Highlanders are known for...

W_U 方向下，steering 一拉到位，模型说 "Highlander basketball. The team has been a part of the NCAA Division I since 1974..."。Highlander 这个 token 被注入了，但后面接的还是 NJIT 体育比赛那一套语境，跟 baseline 的 "their basketball team" 没什么本质区别 —— 只是换了个名字。继续拉 magnitude，跟 47 任总统那个 prompt 一样，模型崩坏成乱码。

SAE 方向下，低 magnitude 没有任何可见效果，输出跟 baseline 一字不差。中等 magnitude 下，模型说 "Glasgow Warriors. The Highlanders are a rugby team based in..."；再高一点，"Scottish heritage, and the Highlanders are a team that is...".

这里最关键的细节是 "Glasgow Warriors" 是真实存在的苏格兰橄榄球队，而 "Highlanders" 同时也是真实存在的苏格兰橄榄球队名字。SAE 没有把答案换成一个 token，它让模型把整个 "NJIT Highlanders" 这个组合重新解读成苏格兰球队，整段输出都在苏格兰橄榄球的语义空间里。这不是 token 注入，是概念重塑。

## 整体对比

W_U 是把概率分布上的一个 token 砸到顶；SAE 是把一整个概念簇（Glasgow、Edinburgh、Scotland、Scottish、Caledonia）一起抬起来，让模型在生成的时候自己挑里面合适的词。所以 W_U 的输出永远是一个固定的 token 加一段勉强续上的话，而 SAE 的输出是一段在概念空间里飘着的、自洽的、保留事实结构的文字。

W_U 的可用 magnitude 区间窄，往上一点点就崩；SAE 的 magnitude 区间宽得多，从中等强度一路拉到很高，模型都还在写连贯的英文，只是越来越饱和地围绕 Scottish 主题展开。

最重要的发现是事实保留这件事：W_U 拉到能 hijack 的程度，事实就被破坏；SAE 拉到能 hijack 的程度，事实仍然保留，只是被重新着色。这就是 lexical 和 concept 这两种 steering 的本质区别。
