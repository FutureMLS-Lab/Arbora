# Public benchmarks

The public-benchmark results of the homepage and of the paper's main results table, as tables. Back to the
[repository README](../README.md).

Setting: the SGLang inference engine on H100 GPUs, one request at a time, 16 tokens verified per step, up to 512
generated tokens, the targets' thinking (reasoning) mode enabled. DFlash2 and Arbora run one after another in three rounds, and their order changes in every round. At
temperature T = 0, every cell reports its throughput (tok/s) in the fastest round, with the AL (acceptance length, the
tokens each decoding step produces) of that round. At T = 1, every cell reports the throughput of its fastest round and the mean AL of the three rounds. The second line in an Arbora cell is the gain over DFlash2,
computed from the unrounded measurements; the mean gain is averaged over the six rows. MT-Bench turn 2 uses the
target's own answer to turn 1. On GLM-5.3-Flash, MBPP omits one problem whose prompt is too long for tree verification.
The target alone, decoding without a drafter, runs one round at T = 0 on the same GPUs.

The benchmark files of all four targets are on
[Hugging Face](https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks): the five sets that do not depend on
the target, the second MT-Bench turn of each target (`mt_bench_turn2_<target>.jsonl`), and the six sets in one file for
Qwen3.8-27B (`pub6.jsonl`), GLM-5.3-Flash and MiniMax-M3.1-Flash (`pub6_<target>.jsonl`).

## T = 0

Averaged over the four targets, Arbora raises the AL by 25.5% and the throughput by 21.6% over DFlash2.

<table>
<thead>
<tr><th rowspan="2" align="left">Benchmark</th><th rowspan="2" align="right">Target<br>alone<br>tok/s</th><th colspan="2">DFlash2</th><th colspan="2">Arbora</th></tr>
<tr><th align="right">AL</th><th align="right">tok/s</th><th align="right">AL</th><th align="right">tok/s</th></tr>
</thead>
<tbody>
<tr><td colspan="6"><b>Qwen3-8B</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">155.4</td><td align="right" valign="top">5.48<br><sub>&nbsp;</sub></td><td align="right" valign="top">629.1<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.66</b><br><sub>+21.4%</sub></td><td align="right" valign="top"><b>730.7</b><br><sub>+16.1%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">155.8</td><td align="right" valign="top">5.49<br><sub>&nbsp;</sub></td><td align="right" valign="top">630.0<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.64</b><br><sub>+21.0%</sub></td><td align="right" valign="top"><b>729.7</b><br><sub>+15.8%</sub></td></tr>
<tr><td valign="top">GSM8K</td><td align="right" valign="top">156.0</td><td align="right" valign="top">6.72<br><sub>&nbsp;</sub></td><td align="right" valign="top">766.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.81</b><br><sub>+16.2%</sub></td><td align="right" valign="top"><b>854.2</b><br><sub>+11.4%</sub></td></tr>
<tr><td valign="top">MATH-500</td><td align="right" valign="top">156.3</td><td align="right" valign="top">6.35<br><sub>&nbsp;</sub></td><td align="right" valign="top">727.7<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.51</b><br><sub>+18.3%</sub></td><td align="right" valign="top"><b>823.1</b><br><sub>+13.1%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">156.2</td><td align="right" valign="top">4.19<br><sub>&nbsp;</sub></td><td align="right" valign="top">485.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>5.34</b><br><sub>+27.2%</sub></td><td align="right" valign="top"><b>590.6</b><br><sub>+21.5%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">150.6</td><td align="right" valign="top">4.09<br><sub>&nbsp;</sub></td><td align="right" valign="top">468.6<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>5.35</b><br><sub>+30.7%</sub></td><td align="right" valign="top"><b>581.7</b><br><sub>+24.1%</sub></td></tr>
<tr><td valign="top"><i>Mean gain</i></td><td></td><td></td><td></td><td align="right"><i>+22.5%</i></td><td align="right"><i>+17.0%</i></td></tr>
<tr><td colspan="6"><b>Qwen3.8-27B</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">89.2</td><td align="right" valign="top">5.07<br><sub>&nbsp;</sub></td><td align="right" valign="top">299.6<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.42</b><br><sub>+26.6%</sub></td><td align="right" valign="top"><b>371.4</b><br><sub>+24.0%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">88.9</td><td align="right" valign="top">5.66<br><sub>&nbsp;</sub></td><td align="right" valign="top">331.3<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.08</b><br><sub>+25.1%</sub></td><td align="right" valign="top"><b>405.5</b><br><sub>+22.4%</sub></td></tr>
<tr><td valign="top">GSM8K</td><td align="right" valign="top">88.7</td><td align="right" valign="top">6.63<br><sub>&nbsp;</sub></td><td align="right" valign="top">374.7<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.98</b><br><sub>+20.4%</sub></td><td align="right" valign="top"><b>440.8</b><br><sub>+17.6%</sub></td></tr>
<tr><td valign="top">MATH-500</td><td align="right" valign="top">89.3</td><td align="right" valign="top">6.05<br><sub>&nbsp;</sub></td><td align="right" valign="top">351.3<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.34</b><br><sub>+21.3%</sub></td><td align="right" valign="top"><b>416.9</b><br><sub>+18.7%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">88.9</td><td align="right" valign="top">4.04<br><sub>&nbsp;</sub></td><td align="right" valign="top">238.8<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>5.29</b><br><sub>+30.9%</sub></td><td align="right" valign="top"><b>305.9</b><br><sub>+28.1%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">88.6</td><td align="right" valign="top">3.72<br><sub>&nbsp;</sub></td><td align="right" valign="top">220.0<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.94</b><br><sub>+32.9%</sub></td><td align="right" valign="top"><b>286.1</b><br><sub>+30.1%</sub></td></tr>
<tr><td valign="top"><i>Mean gain</i></td><td></td><td></td><td></td><td align="right"><i>+26.2%</i></td><td align="right"><i>+23.5%</i></td></tr>
<tr><td colspan="6"><b>GLM-5.3-Flash</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">189.6</td><td align="right" valign="top">6.55<br><sub>&nbsp;</sub></td><td align="right" valign="top">562.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.93</b><br><sub>+21.1%</sub></td><td align="right" valign="top"><b>676.4</b><br><sub>+20.2%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">189.6</td><td align="right" valign="top">7.05<br><sub>&nbsp;</sub></td><td align="right" valign="top">606.3<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>8.46</b><br><sub>+20.1%</sub></td><td align="right" valign="top"><b>719.3</b><br><sub>+18.6%</sub></td></tr>
<tr><td valign="top">GSM8K</td><td align="right" valign="top">188.0</td><td align="right" valign="top">6.80<br><sub>&nbsp;</sub></td><td align="right" valign="top">572.3<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>8.43</b><br><sub>+24.0%</sub></td><td align="right" valign="top"><b>692.5</b><br><sub>+21.0%</sub></td></tr>
<tr><td valign="top">MATH-500</td><td align="right" valign="top">189.5</td><td align="right" valign="top">7.19<br><sub>&nbsp;</sub></td><td align="right" valign="top">615.4<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>8.70</b><br><sub>+21.1%</sub></td><td align="right" valign="top"><b>732.4</b><br><sub>+19.0%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">189.5</td><td align="right" valign="top">3.77<br><sub>&nbsp;</sub></td><td align="right" valign="top">342.6<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.83</b><br><sub>+28.1%</sub></td><td align="right" valign="top"><b>437.7</b><br><sub>+27.8%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">188.8</td><td align="right" valign="top">3.71<br><sub>&nbsp;</sub></td><td align="right" valign="top">330.7<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.82</b><br><sub>+29.8%</sub></td><td align="right" valign="top"><b>427.3</b><br><sub>+29.2%</sub></td></tr>
<tr><td valign="top"><i>Mean gain</i></td><td></td><td></td><td></td><td align="right"><i>+24.0%</i></td><td align="right"><i>+22.6%</i></td></tr>
<tr><td colspan="6"><b>MiniMax-M3.1-Flash</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">203.5</td><td align="right" valign="top">5.47<br><sub>&nbsp;</sub></td><td align="right" valign="top">532.2<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.05</b><br><sub>+28.9%</sub></td><td align="right" valign="top"><b>657.7</b><br><sub>+23.6%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">203.1</td><td align="right" valign="top">5.39<br><sub>&nbsp;</sub></td><td align="right" valign="top">524.0<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.83</b><br><sub>+26.9%</sub></td><td align="right" valign="top"><b>639.7</b><br><sub>+22.1%</sub></td></tr>
<tr><td valign="top">GSM8K</td><td align="right" valign="top">200.2</td><td align="right" valign="top">5.37<br><sub>&nbsp;</sub></td><td align="right" valign="top">504.5<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.95</b><br><sub>+29.4%</sub></td><td align="right" valign="top"><b>612.7</b><br><sub>+21.5%</sub></td></tr>
<tr><td valign="top">MATH-500</td><td align="right" valign="top">202.9</td><td align="right" valign="top">5.82<br><sub>&nbsp;</sub></td><td align="right" valign="top">570.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.37</b><br><sub>+26.5%</sub></td><td align="right" valign="top"><b>685.3</b><br><sub>+20.0%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">203.3</td><td align="right" valign="top">3.14<br><sub>&nbsp;</sub></td><td align="right" valign="top">325.8<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.16</b><br><sub>+32.5%</sub></td><td align="right" valign="top"><b>413.0</b><br><sub>+26.7%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">201.5</td><td align="right" valign="top">3.27<br><sub>&nbsp;</sub></td><td align="right" valign="top">329.8<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.30</b><br><sub>+31.5%</sub></td><td align="right" valign="top"><b>415.5</b><br><sub>+26.0%</sub></td></tr>
<tr><td valign="top"><i>Mean gain</i></td><td></td><td></td><td></td><td align="right"><i>+29.3%</i></td><td align="right"><i>+23.3%</i></td></tr>
</tbody>
</table>

## T = 1

Averaged over the four targets, Arbora raises the AL by 27.6% and the throughput by 23.9% over DFlash2.

<table>
<thead>
<tr><th rowspan="2" align="left">Benchmark</th><th colspan="2">DFlash2</th><th colspan="2">Arbora</th></tr>
<tr><th align="right">AL</th><th align="right">tok/s</th><th align="right">AL</th><th align="right">tok/s</th></tr>
</thead>
<tbody>
<tr><td colspan="5"><b>Qwen3-8B</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">4.93<br><sub>&nbsp;</sub></td><td align="right" valign="top">562.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.16</b><br><sub>+25.1%</sub></td><td align="right" valign="top"><b>672.4</b><br><sub>+19.4%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">4.78<br><sub>&nbsp;</sub></td><td align="right" valign="top">546.8<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>5.99</b><br><sub>+25.4%</sub></td><td align="right" valign="top"><b>654.3</b><br><sub>+19.7%</sub></td></tr>
<tr><td valign="top">GSM8K</td><td align="right" valign="top">5.63<br><sub>&nbsp;</sub></td><td align="right" valign="top">640.8<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.81</b><br><sub>+21.1%</sub></td><td align="right" valign="top"><b>741.1</b><br><sub>+15.6%</sub></td></tr>
<tr><td valign="top">MATH-500</td><td align="right" valign="top">5.54<br><sub>&nbsp;</sub></td><td align="right" valign="top">630.3<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.73</b><br><sub>+21.7%</sub></td><td align="right" valign="top"><b>734.3</b><br><sub>+16.5%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">3.57<br><sub>&nbsp;</sub></td><td align="right" valign="top">412.7<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.70</b><br><sub>+31.6%</sub></td><td align="right" valign="top"><b>524.5</b><br><sub>+27.1%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">3.48<br><sub>&nbsp;</sub></td><td align="right" valign="top">398.2<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.58</b><br><sub>+31.5%</sub></td><td align="right" valign="top"><b>500.7</b><br><sub>+25.7%</sub></td></tr>
<tr><td valign="top"><i>Mean gain</i></td><td></td><td></td><td align="right"><i>+26.1%</i></td><td align="right"><i>+20.7%</i></td></tr>
<tr><td colspan="5"><b>Qwen3.8-27B</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">3.56<br><sub>&nbsp;</sub></td><td align="right" valign="top">213.5<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.66</b><br><sub>+31.0%</sub></td><td align="right" valign="top"><b>273.3</b><br><sub>+28.0%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">3.82<br><sub>&nbsp;</sub></td><td align="right" valign="top">225.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.90</b><br><sub>+28.3%</sub></td><td align="right" valign="top"><b>284.0</b><br><sub>+25.7%</sub></td></tr>
<tr><td valign="top">GSM8K</td><td align="right" valign="top">4.93<br><sub>&nbsp;</sub></td><td align="right" valign="top">283.1<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.06</b><br><sub>+23.0%</sub></td><td align="right" valign="top"><b>340.3</b><br><sub>+20.2%</sub></td></tr>
<tr><td valign="top">MATH-500</td><td align="right" valign="top">4.33<br><sub>&nbsp;</sub></td><td align="right" valign="top">252.8<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>5.41</b><br><sub>+24.9%</sub></td><td align="right" valign="top"><b>310.1</b><br><sub>+22.6%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">2.97<br><sub>&nbsp;</sub></td><td align="right" valign="top">175.2<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>3.82</b><br><sub>+28.9%</sub></td><td align="right" valign="top"><b>223.0</b><br><sub>+27.2%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">2.84<br><sub>&nbsp;</sub></td><td align="right" valign="top">169.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>3.71</b><br><sub>+30.7%</sub></td><td align="right" valign="top"><b>216.1</b><br><sub>+27.2%</sub></td></tr>
<tr><td valign="top"><i>Mean gain</i></td><td></td><td></td><td align="right"><i>+27.8%</i></td><td align="right"><i>+25.2%</i></td></tr>
<tr><td colspan="5"><b>GLM-5.3-Flash</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">5.78<br><sub>&nbsp;</sub></td><td align="right" valign="top">500.3<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.12</b><br><sub>+23.3%</sub></td><td align="right" valign="top"><b>607.3</b><br><sub>+21.4%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">6.03<br><sub>&nbsp;</sub></td><td align="right" valign="top">521.0<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.39</b><br><sub>+22.6%</sub></td><td align="right" valign="top"><b>632.2</b><br><sub>+21.3%</sub></td></tr>
<tr><td valign="top">GSM8K</td><td align="right" valign="top">6.18<br><sub>&nbsp;</sub></td><td align="right" valign="top">521.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.72</b><br><sub>+25.0%</sub></td><td align="right" valign="top"><b>637.2</b><br><sub>+22.1%</sub></td></tr>
<tr><td valign="top">MATH-500</td><td align="right" valign="top">6.24<br><sub>&nbsp;</sub></td><td align="right" valign="top">534.9<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>7.63</b><br><sub>+22.2%</sub></td><td align="right" valign="top"><b>647.4</b><br><sub>+21.0%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">3.32<br><sub>&nbsp;</sub></td><td align="right" valign="top">301.3<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.34</b><br><sub>+30.7%</sub></td><td align="right" valign="top"><b>393.4</b><br><sub>+30.6%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">3.25<br><sub>&nbsp;</sub></td><td align="right" valign="top">289.2<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>4.24</b><br><sub>+30.5%</sub></td><td align="right" valign="top"><b>381.9</b><br><sub>+32.0%</sub></td></tr>
<tr><td valign="top"><i>Mean gain</i></td><td></td><td></td><td align="right"><i>+25.7%</i></td><td align="right"><i>+24.7%</i></td></tr>
<tr><td colspan="5"><b>MiniMax-M3.1-Flash</b></td></tr>
<tr><td valign="top">HumanEval</td><td align="right" valign="top">4.36<br><sub>&nbsp;</sub></td><td align="right" valign="top">428.0<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>5.75</b><br><sub>+31.8%</sub></td><td align="right" valign="top"><b>544.9</b><br><sub>+27.3%</sub></td></tr>
<tr><td valign="top">MBPP</td><td align="right" valign="top">4.45<br><sub>&nbsp;</sub></td><td align="right" valign="top">434.1<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>5.77</b><br><sub>+29.5%</sub></td><td align="right" valign="top"><b>541.7</b><br><sub>+24.8%</sub></td></tr>
<tr><td valign="top">GSM8K</td><td align="right" valign="top">4.52<br><sub>&nbsp;</sub></td><td align="right" valign="top">428.6<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>5.88</b><br><sub>+30.0%</sub></td><td align="right" valign="top"><b>527.3</b><br><sub>+23.0%</sub></td></tr>
<tr><td valign="top">MATH-500</td><td align="right" valign="top">4.91<br><sub>&nbsp;</sub></td><td align="right" valign="top">484.0<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>6.32</b><br><sub>+28.8%</sub></td><td align="right" valign="top"><b>588.9</b><br><sub>+21.7%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 1</td><td align="right" valign="top">2.70<br><sub>&nbsp;</sub></td><td align="right" valign="top">280.8<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>3.61</b><br><sub>+33.4%</sub></td><td align="right" valign="top"><b>356.9</b><br><sub>+27.1%</sub></td></tr>
<tr><td valign="top">MT-Bench turn 2</td><td align="right" valign="top">2.76<br><sub>&nbsp;</sub></td><td align="right" valign="top">277.8<br><sub>&nbsp;</sub></td><td align="right" valign="top"><b>3.63</b><br><sub>+31.7%</sub></td><td align="right" valign="top"><b>351.8</b><br><sub>+26.7%</sub></td></tr>
<tr><td valign="top"><i>Mean gain</i></td><td></td><td></td><td align="right"><i>+30.9%</i></td><td align="right"><i>+25.1%</i></td></tr>
</tbody>
</table>
