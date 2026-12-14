+++
date = 2026-08-08T09:00:00+09:00
draft = false
title = 'Inference will become a commodity'
description = 'My thoughts on how open source and coding agents are changing the economics of AI inference, and where hardware and infrastructure still matter.'
categories = ['Thoughts']
+++

I’ve just read a really [interesting article](https://x.com/lightseekorg/status/2085530676108157425) from the [LightSeek Foundation](https://x.com/lightseekorg), and here are some of my thoughts after reading it. This is non-technical, just me yapping my afterthoughts.

## Summary

In the past, having a strong proprietary inference engine itself could be a meaningful moat. Techniques like continuous batching, PagedAttention, speculative decoding, better kernels, quantization, and later P/D disaggregation were difficult enough that strong in-house engineering could genuinely differentiate a provider.

Now this advantage is shrinking. Many of these techniques are now widely understood and mostly available in open-source engines like vLLM and SGLang, which are already [very capable](https://x.com/cHHillee/status/1949331629035712981). Building a fully independent inference engine therefore gives much less advantage than it used to.

Even more so, coding agents are accelerating this trend. I’ll talk more about this later, but the important question for a moat isn’t how technically difficult something is. It’s how long it takes competitors to reproduce it. The most complicated kernels or runtime abstractions still require exceptional experts, but overall, LLMs seem quite capable of optimizing performance in general ([@waterloo\_intern’s post](https://x.com/waterloo_intern/status/2084426439034540297), [Jia Yangqing’s post](https://x.com/jiayq/status/2082135245776920681), [Retire the Abstractions](https://hazyresearch.stanford.edu/blog/2026-08-05-retire-the-abstractions)). Economic moat gets much weaker as agents and open source let everyone else catch up within weeks.

This nudges the inference providers to shift above and differentiate through things outside the raw engine, including reliability, observability, enterprise features, Day-0 model support, and especially access to GPU capacity.

This pushes inference toward a capital-intensive infrastructure business. Once providers have roughly comparable software and reliability, the ability to secure thousands of GPUs, manage heterogeneous fleets, negotiate supply, and provision capacity for large customers becomes a bigger differentiator. So in the long term, most of the moat will go all the way down to physical infrastructure.

## Now, my thoughts

I strongly agree with the overall take that frontier AI inference is becoming a capital-intensive infrastructure business. Code is getting cheap. Engineering it is still hard, but the moat around engineering is getting weaker ([one example](https://intentlab.ai/blog/turn-your-intent-into-production-systems)). This leads to the idea of the “token factory,” where users don’t care which engine, runtime, or kernel optimization is used. They just want as many tokens as possible, as cheaply as possible, while meeting their service-level objectives (SLOs).

I also want to talk about heterogeneous hardware. I feel like other non-NVIDIA AI processors have a chance to take a larger share of this pie. This includes [@AMD](https://x.com/AMD) GPUs, [@Huawei](https://x.com/Huawei) Ascend NPUs, [@Google](https://x.com/Google) TPUs, and [@Rebellions\_inc](https://x.com/Rebellions_inc) NPUs. I am quite bullish on these companies if they can make their hardware reasonably cheaper and more energy-efficient, which I believe at least Rebellions is doing.

Of course, NVIDIA still gets the best performance, but in most cases, we don’t need to serve at the fastest speed possible. NPUs and ASICs were introduced to reduce cost and power consumption.

Just like cloud services, it’s ultimately about how cheaply you can serve as many tokens as possible. I watched [an interview in Korean](https://youtu.be/6lbBZRCXW7k?t=250) with Rebellions CEO Sunghyun Park about their vision of becoming an AI infrastructure company. Here’s my English rendering of what he said around 4:10.

> **Inference will eventually become a commodity.** Just as no one cares whether the networking equipment carrying a phone call is made by Cisco or someone else, once AI inference reaches a sufficient baseline level of performance, what matters will no longer be which chip is being used, but how cheaply it can produce tokens.

While there are many challenges and reasons NPUs might not make it (due to capital requirements, software stacks, or other reasons) I am quite bullish on NPUs and ASICs in general. Who cares whether it’s an NVIDIA GPU or some random chip as long as they produce the same tokens?

The moat seems to be moving slowly towards energy, infrastructure, electricity costs, and hardware-software codesign on how to manage these “physical” chips at scale reliably and efficiently.

So, is the software moat completely dead? I don't have a sharp answer for this yet but I do think the moat has definitely weakened. As explained above, it is because an economic moat is not determined by how hard or important something is, but by how easy it is to copy and be replaceable (or [supply and demand ratio](https://youtu.be/CcP8db8TeKI?t=851)). Agents are definitely lowering that barrier.

One good thing about software, though, is that the feedback cycle and the duration of experimentation are much shorter, so we can try out different ideas much quicker, while hardware still needs cycles and much longer iterations. There still seem to be a lot more areas to experiment with.

For example, I bet that making better use of serving pods will become more important. It still feels under-explored in production. Serving traffic is quite [bursty](https://arxiv.org/abs/2401.17644) and often has low concurrency. This means that sometimes the GPUs are not fully utilized and you don’t need that many GPUs to serve the workload. Then we could dynamically reallocate those GPUs to other things such as in-house training or RL rollouts. Perhaps we could even create a market where users submit offline workloads to a provider at a cheap price, and the provider processes them whenever it has surplus capacity. I thought this was original, but it turns out there are already several papers on related ideas, including [ROSE](https://arxiv.org/abs/2605.06534) and [Harli](https://arxiv.org/abs/2511.11729), lol. Still, I haven’t seen it widely deployed in production.

I still haven’t fully organized my thoughts on how the software moat is actually changing (or whether much of one remains), but my current guess is that the remaining advantage will come from much tighter coupling with hardware, including networking, memory hierarchy, and accelerator runtimes and operating systems. But I definitely should think more about this and maybe share in a future post.

Anyways, this was a great read to review the history of the rapid growth of inference and where it is heading. Highly recommend reading the original piece and would love to hear other people's thoughts.

[Originally posted on X](https://x.com/junupark_/status/2085748783057699251).
