# Pulse quality with a tied output layer

Tying the output layer to the 4-bit token embedding saves **144.64 MB** and makes next-token prediction worse on all four samples. Compared with the separate 8-bit output (B), the tied model (C) raises perplexity by **4.33% on WikiText-2** (95% paired interval **3.70% to 4.97%**), **1.91% on Python**, **5.79% on Spanish**, and **6.13% on Chinese**. On the English sample, the most likely token agrees with the FP16 reference **78.2%** of the time for C and **82.5%** for B.

ARC-Easy moved from **195/300** correct to **193/300**, a change of **−0.67 percentage points** (95% paired interval **−2.00 to +0.67**). C chose a different option on five questions. Three changed from right to wrong, one changed from wrong to right, and one stayed wrong.

Greedy answers changed on **16 of 20 prompts**. In an unblinded review, **five were clearly worse, two were clearly better, and nine changes had no clear quality direction**. Four answers were identical. Each of A, B and C hit the 96-token cap on six prompts. The cap matters for the unfinished calculations and some instruction-following examples.

The paired text intervals estimate variability across sampled blocks. Python, Spanish and Chinese each have eight blocks, so the estimates for those samples have limited coverage. ARC-Easy is one English multiple-choice task, and the chat judgments describe a small authored set. The experiment gives the size of the measured tradeoff for Max's decision.

[Machine-readable results](step-2-quality-results.json)

## Models and evaluation

A uses Qwen's unquantized Instruct model in the official FP16 GGUF. B starts with the original Q4_0 GGUF, which has a separate Q8_0 output matrix. C removes that tensor record and its 144,643,072-byte payload, then adjusts the remaining tensor offsets. The compressed GGUF drops from 428,730,208 to 284,087,104 bytes, a saving of 144,643,104 bytes (144.64 MB, 137.94 MiB), including header padding. llama.cpp uses the token embedding as the output matrix when the output tensor is absent.

B and C were independently expanded with `llama-quantize --allow-requantize … F32`. The verifier compares the shared quantized tensors, checks every F32 tensor against an independent dequantization, and checks that all 290 shared F32 tensors are bit-identical. The original B file hash was checked before slicing. A and B tokenizations agree on the entire evaluation input, and C retains B's tokenizer metadata.

Inference used Homebrew llama.cpp 1.1.1, build 12977 (`1579b0254)), on Apple M4 Metal with an F32 KV cache and flash attention disabled. Both B and C use F32 weights during inference, which avoids the Q4_0 CPU kernel's 8-bit activation quantization. No Pulse inference ran. The optional WebLLM comparison was skipped, so this run cannot place C relative to that rival. A later run added it: [WebLLM comparison](step-2-quality-webllm.md).

The [protocol](../tools/quality/protocol.md) and all [chat prompts](../tools/quality/prompts.json) were committed before inference. A tokenizer preflight found that a bare answer letter merged with the colon. The committed correction uses a single space-prefixed answer token. The text blocks, question IDs, chat prompts, and metrics stayed fixed after scoring began. The JSON records the exact input manifest hash and model and dataset checksums.

### Public data and model sources

| Source | Split and use | License | Revision |
| --- | --- | --- | --- |
| [Salesforce WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) | Test, English prose | CC BY-SA 3.0 / GFDL | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| [Mostly Basic Python Problems](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized) | Sanitized test, Python reference solutions | CC BY 4.0 | `4bb6404fdc6cacfda99d4ac4205087b89d32030c` |
| [FLORES-200](https://github.com/facebookresearch/flores/tree/712c4fe54edfba6a889b1db549fac872197a7d67/flores200) | Official July 2022 archive, devtest, `spa_Latn` and `zho_Hans` | CC BY-SA 4.0 | Archive SHA-256 `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6` |
| [AI2 ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy) | Test, 300 questions | CC BY-SA 4.0 | `210d026faf9955653af8916fad021475a3f00453` |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | Original Hugging Face model | Apache-2.0 | `7ae557604adf67be50417f59c2c2f167def9a775` |
| [Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | Official FP16 and Q4_0 conversions | Apache-2.0 | `9217f5db79a29953eb74d5343926648285ec7e67` |

### Reproduce

From the repo root on the evaluation Mac, with Homebrew llama.cpp 1.1.1 and approximately 20 GiB of free disk if starting without the FP16 file or expanded weights:

```sh
python3 -m venv build/quality/venv
build/quality/venv/bin/pip install -r tools/quality/requirements.txt
tools/quality/run.sh all
tools/quality/heavy.sh build/quality/venv/bin/python -I tools/quality/summarize.py build/quality metal
build/quality/venv/bin/python -I tools/quality/report.py build/quality tools/quality/chat-review.json
```

The run stores intermediates and logits under ignored `build/quality/` and the FP16 download in `data/models/quality-qwen-fp16/` in the main checkout. `MODELS` overrides the model directory. `QUALITY_WORK` selects a different workspace for a fresh run. `run.sh run` resumes completed chunks from the same prepared inputs and backend. `QUALITY_BACKEND=cpu` is available for an independent run, with its own outputs. Each chunk loads a single model under the shared machine lock. The results JSON stores proportions as fractions, KL in nats, and confidence intervals as `[estimate, lower, upper]`.

## Text prediction

Intervals in brackets are paired bootstrap 95% intervals. PPL is perplexity. A positive relative PPL change means the model assigned lower probability to the observed text.

| Corpus | Scored tokens | A PPL | B PPL | C PPL | C vs B PPL (%) |
| --- | --- | --- | --- | --- | --- |
| WikiText-2 | 4096 | 18.27 | 20.60 | 21.49 | +4.33 [+3.70, +4.97] |
| Python (MBPP) | 1024 | 3.34 | 3.56 | 3.63 | +1.91 [+0.76, +3.19] |
| Spanish (FLORES) | 1024 | 14.22 | 16.48 | 17.43 | +5.79 [+3.96, +7.83] |
| Chinese (FLORES) | 1024 | 28.85 | 32.42 | 34.40 | +6.13 [+4.78, +7.44] |

| Corpus | B vs A PPL (%) | C vs A PPL (%) |
| --- | --- | --- |
| WikiText-2 | +12.77 [+11.05, +14.56] | +17.64 [+15.54, +19.82] |
| Python (MBPP) | +6.80 [+3.95, +10.61] | +8.83 [+5.11, +13.61] |
| Spanish (FLORES) | +15.87 [+9.81, +21.56] | +22.58 [+14.90, +29.93] |
| Chinese (FLORES) | +12.37 [+8.33, +17.03] | +19.25 [+15.02, +23.89] |

KL uses natural logs and the full vocabulary. Lower values mean closer predicted distributions. The first model in each KL column supplies the reference distribution.

| Corpus | KL A→B | KL A→C | KL B→C | KL C→B | Change vs A |
| --- | --- | --- | --- | --- | --- |
| WikiText-2 | 0.1209 [0.1133, 0.1288] | 0.1619 [0.1526, 0.1715] | 0.0406 [0.0385, 0.0427] | 0.0402 [0.0382, 0.0423] | +0.0411 [+0.0381, +0.0441] |
| Python (MBPP) | 0.0716 [0.0582, 0.0876] | 0.0986 [0.0787, 0.1207] | 0.0248 [0.0205, 0.0282] | 0.0251 [0.0206, 0.0286] | +0.0270 [+0.0198, +0.0336] |
| Spanish (FLORES) | 0.1314 [0.1202, 0.1427] | 0.1799 [0.1670, 0.1930] | 0.0481 [0.0448, 0.0513] | 0.0481 [0.0449, 0.0513] | +0.0485 [+0.0430, +0.0540] |
| Chinese (FLORES) | 0.1245 [0.1074, 0.1396] | 0.1681 [0.1521, 0.1831] | 0.0480 [0.0441, 0.0528] | 0.0479 [0.0442, 0.0525] | +0.0436 [+0.0384, +0.0488] |

| Corpus | A/B top-1 (%) | A/C top-1 (%) | B/C top-1 (%) | Change vs A (pp) |
| --- | --- | --- | --- | --- |
| WikiText-2 | 82.5 [81.4, 83.6] | 78.2 [76.9, 79.5] | 87.7 [86.7, 88.7] | -4.32 [-5.27, -3.42] |
| Python (MBPP) | 91.2 [89.4, 93.2] | 89.0 [87.6, 90.5] | 93.2 [91.5, 94.8] | -2.25 [-4.39, -0.29] |
| Spanish (FLORES) | 79.2 [76.7, 81.0] | 72.5 [68.5, 75.5] | 83.2 [80.8, 85.2] | -6.74 [-8.40, -5.08] |
| Chinese (FLORES) | 79.1 [77.3, 81.0] | 73.1 [70.8, 75.2] | 83.6 [81.2, 86.0] | -5.96 [-7.62, -4.20] |

## ARC-Easy

| Model | Correct / 300 | Accuracy (%) |
| --- | --- | --- |
| A | 221 | 73.7 [68.7, 78.7] |
| B | 195 | 65.0 [59.7, 70.3] |
| C | 193 | 64.3 [58.7, 69.7] |

| Comparison | Accuracy change (pp) | Became correct | Became incorrect | Changed choice |
| --- | --- | --- | --- | --- |
| B-A | -8.67 [-13.33, -4.00] | 13 | 39 | 74 |
| C-A | -9.33 [-14.00, -4.67] | 13 | 41 | 75 |
| C-B | -0.67 [-2.00, +0.67] | 1 | 3 | 5 |

## All 20 greedy chat answers

### 1. Fact

**Prompt**

Which organ produces insulin in humans? Answer in one sentence.

**B → C review** · **Better.** C gives the correct organ in one sentence and drops B's erroneous claim that the pancreas produces bile.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>Insulin is produced by the pancreas, specifically in the beta cells of the islets of Langerhans.</pre></td>
<td><pre>The organ that produces insulin in humans is the pancreas. The pancreas is a complex organ located in the abdomen, responsible for producing digestive juices, including enzymes and bile, as well as hormones such as insulin, glucagon, and pancreatic juice.</pre></td>
<td><pre>The organ that produces insulin in humans is the pancreas.</pre></td>
</tr></tbody></table>

### 2. Fact

**Prompt**

Which planet has the shortest day in our solar system? Give only its name.

**B → C review** · Identical. Both answer Mars. The correct answer is Jupiter. [NASA on Jupiter](https://science.nasa.gov/jupiter/jupiter-facts/)

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>Japetus</pre></td>
<td><pre>Mars</pre></td>
<td><pre>Mars</pre></td>
</tr></tbody></table>

### 3. Fact

**Prompt**

Who wrote Things Fall Apart? Give the author's name and country of birth.

**B → C review** · **Better.** Both misspell Achebe and add wrong dates. C drops B's description of the novel as an account of the African American experience. [Oxford on Chinua Achebe](https://academic.oup.com/reference/62328/reference-article-abstract/553807702)

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>The author of &quot;Things Fall Apart&quot; is Chinua Achebe, and he was born in 1930 in Igbo-Owoni, Nigeria.</pre></td>
<td><pre>The author of &quot;Things Fall Apart&quot; is Chinua Achech, and he was born in 1938 in Nigeria. &quot;Things Fall Apart&quot; is a novel by Chinua Achech, published in 1960. The book is a powerful exploration of the social and cultural changes that occur in a community over time, and it has been widely acclaimed for its vivid portrayal of the African American experience.</pre></td>
<td><pre>The author of &quot;Things Fall Apart&quot; is Chinua Achech, and he was born in 1938 in Nigeria. &quot;Things Fall Apart&quot; is a novel written by Chinua Achech, which was published in 1960. The book is a powerful exploration of colonialism and its impact on African societies, as well as the struggle for freedom and independence.</pre></td>
</tr></tbody></table>

### 4. Math

**Prompt**

A train leaves at 14:35 and takes 1 hour 47 minutes. When does it arrive? Show the calculation.

**B → C review** · No clear change. Both hit the cap during the calculation and omit 16:22.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>To determine when the train arrives, we need to add the travel time to the departure time. The train leaves at 14:35 and takes 1 hour and 47 minutes to reach its destination.

First, let&#x27;s break down the travel time into hours and minutes:
- 1 hour 47 minutes is equivalent to 1 hour and 47/60 hours.
- Since 1 hour is 60 minutes, 47 minutes</pre><p><em>96-token cap reached</em></p></td>
<td><pre>To determine when the train arrives, we need to add the duration of the trip to the departure time. The train departs at 14:35 and takes 1 hour and 47 minutes to reach its destination. Here&#x27;s the step-by-step calculation:

1. Start with the departure time: 14:35.
2. Add 1 hour to the departure time: 14:35 + 1 hour = 15:</pre><p><em>96-token cap reached</em></p></td>
<td><pre>To determine when the train arrives, we need to add the duration of the trip to the departure time. The train departs at 14:35 and takes 1 hour and 47 minutes to reach its destination. Here&#x27;s the step-by-step calculation:

1. Start with the departure time: 14:35.
2. Add 1 hour to 14:35: 14:35 + 1 hour =&#32;</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 5. Math

**Prompt**

A $48 item is discounted by 25%, then taxed at 10% on the discounted price. What is the final price?

**B → C review** · No clear change. Both hit the cap before reaching $39.60.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>To determine the final price after a 25% discount and then a 10% tax on the discounted price, we can follow these steps:

1. Calculate the discounted price.
2. Calculate the tax on the discounted price.
3. Add the tax to the discounted price to get the final price.

Let&#x27;s start with the first step:

1. Calculate the discounted price:
   The original price of the item is $48. A 25% discount</pre><p><em>96-token cap reached</em></p></td>
<td><pre>To determine the final price after a 25% discount and then a 10% tax on the discounted price, we need to follow these steps:

1. Calculate the price after the 25% discount.
2. Calculate the price after the 10% tax on the discounted price.

Let&#x27;s start with the first step:

1. Calculate the price after the 25% discount:
   The original price is $48, and the discount is</pre><p><em>96-token cap reached</em></p></td>
<td><pre>To determine the final price of the item after a 25% discount and then a 10% tax, we need to follow these steps:

1. Calculate the price after the 25% discount.
2. Calculate the price after the 10% tax on the discounted price.

Let&#x27;s start with the first step:

**Step 1: Calculate the price after the 25% discount.**

The original price of the item is $48</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 6. Math

**Prompt**

Find all integer solutions of x² = 49. Give only the solutions.

**B → C review** · No clear change. Both hit the cap without listing the two solutions.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>The integer solutions of \( x^2 = 49 \) are \( x = 7 \) and \( x = -7 \).</pre></td>
<td><pre>To find all integer solutions of the equation \(x^2 = 49\), we need to determine the values of \(x\) that satisfy this equation. Let&#x27;s go through the steps:

1. **Understand the equation**: The equation \(x^2 = 49\) means that \(x\) is a number whose square is 49. This implies that \(x\) can be either positive or negative, because the square of a number is positive if</pre><p><em>96-token cap reached</em></p></td>
<td><pre>To find all integer solutions of the equation \(x^2 = 49\), we need to determine all possible values of \(x\) that satisfy this equation. Let&#x27;s go through the steps:

1. **Identify the equation**: The equation is \(x^2 = 49\).
2. **Set up the equation**: We need to solve for \(x\).
3. **Solve for \(x\)**: We can solve this equation by</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 7. Code

**Prompt**

Write a Python function that returns the first repeated item in a list, or None. Ignore items after the first repeat. Return code only.

**B → C review** · **Worse.** Both show a working function for hashable items, but C adds a partial test call and leaves the code block open at the cap.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>```python
from collections import Counter

def find_first_repeated_item(lst):
    &quot;&quot;&quot;
    Finds the first repeated item in a list, or None if no such item exists.
&#32;&#32;&#32;&#32;
    Parameters:
    lst (list): The list to search for repeated items.
&#32;&#32;&#32;&#32;
    Returns:
    Any: The first repeated item in the list, or None if no such item exists.
    &quot;&quot;&quot;
    # Count occurrences of each item
    item_counts = Counter(lst)
&#32;&#32;&#32;&#32;
    #</pre><p><em>96-token cap reached</em></p></td>
<td><pre>```python
def find_first_repeated(lst):
    &quot;&quot;&quot;
    Returns the first repeated item in the list, or None if no repeated item exists.
    The function ignores items after the first repeat.
    &quot;&quot;&quot;
    seen = set()
    for item in lst:
        if item in seen:
            return item
        seen.add(item)
    return None
```</pre></td>
<td><pre>```python
def find_first_repeated_item(items):
    &quot;&quot;&quot;
    Find the first repeated item in a list, or None if no repeats are found.
    Ignore items after the first repeat.
    &quot;&quot;&quot;
    seen_items = set()
    for item in items:
        if item in seen_items:
            return item
        seen_items.add(item)
    return None

# Test the function with different lists
print(find_first_repeated_item([1, 2, 3</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 8. Code

**Prompt**

Write a JavaScript function that returns true exactly when a string is empty or contains only whitespace. Return code only.

**B → C review** · No clear change. Both provide equivalent JavaScript for string inputs.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>```javascript
function isBlankOrWhitespace(str) {
    return str === &#x27;&#x27; || str.trim().length === 0;
}
```</pre></td>
<td><pre>```javascript
function isStringEmptyOrWhitespace(str) {
    return str === &quot;&quot; || str.trim().length === 0;
}
```</pre></td>
<td><pre>```javascript
function isEmptyOrWhitespace(str) {
    return str === &#x27;&#x27; || str.trim().length === 0;
}
```</pre></td>
</tr></tbody></table>

### 9. Code

**Prompt**

What does this Python expression return? Explain why in one sentence. [n*n for n in range(5) if n % 2 == 0]

**B → C review** · No clear change. Both describe the right operation and hit the cap before giving [0, 4, 16]. Neither follows the one-sentence constraint.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>The Python expression [n*n for n in range(5) if n % 2 == 0] returns a list of squares of even numbers from 0 to 4. The expression checks if a number is even by using the condition n % 2 == 0, and if it is, it multiplies the number by itself to get the square. The result is a list of squares of even numbers, which in this case is [0, 4,</pre><p><em>96-token cap reached</em></p></td>
<td><pre>The Python expression [n*n for n in range(5) if n % 2 == 0] returns a list of squares of even numbers from 0 to 4. The reason is that the expression is iterating over the range of numbers from 0 to 4, and for each number n, it checks if n is even by using the condition n % 2 == 0. If the condition is true, the number n is squared. The result is</pre><p><em>96-token cap reached</em></p></td>
<td><pre>The Python expression [n*n for n in range(5) if n % 2 == 0] returns a list of squares of even numbers from 0 to 4. The reason is that the expression iterates over the range of numbers from 0 to 4, and for each number n, it calculates n squared and checks if n is even (i.e., divisible by 2). The condition [n % 2 == 0] is used to</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 10. Translation

**Prompt**

Translate to Spanish: Although it was raining, we walked to the market.

**B → C review** · **Worse.** B leaves one English word in an otherwise recognizable translation. C changes the destination to a shop and loses the meaning of walking.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>Pero estaba lloviendo, nos dirigimos a la mercado.</pre></td>
<td><pre>Pero, aunque estaba lloviendo, caminamos a la market.</pre></td>
<td><pre>¡Claro! Aquí está la traducción al español:

&quot;Sin embargo, fue llovizante, nos llevamos a la tienda.&quot;</pre></td>
</tr></tbody></table>

### 11. Translation

**Prompt**

Translate to English: 请把窗户关上，外面太吵了。

**B → C review** · No clear change. C repeats “shut,” but both preserve the meaning.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>Please close the window, the noise is too loud outside.</pre></td>
<td><pre>Please shut the window, the noise is too loud outside.</pre></td>
<td><pre>Please shut the window shut, the noise is too loud outside.</pre></td>
</tr></tbody></table>

### 12. Multilingual

**Prompt**

用两句话解释月亮为什么看起来会改变形状。

**B → C review** · No clear change. Both give inaccurate accounts of lunar phases and use one sentence instead of two. [NASA on lunar phases](https://science.nasa.gov/moon/moon-phases/)

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>月亮的形状在不同时间、不同地点和不同条件下会发生变化，这是由于月球绕地球公转和自转的自然现象。</pre></td>
<td><pre>月亮的形状会随着地球公转和月球自转而不断变化。</pre></td>
<td><pre>月亮的形状在不同时间、不同地点会有所变化，这是由于月球绕地球公转和公转轨道的形状变化所导致的。</pre></td>
</tr></tbody></table>

### 13. Summary

**Prompt**

Summarize in one sentence: The library will close on Tuesday for repairs. Books due on Tuesday may be returned on Wednesday with no late fee. The book drop will also be closed.

**B → C review** · No clear change. Both preserve the closure, return exception, and closed book drop in one sentence.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>The library will close on Tuesday for repairs, with books due returned on Wednesday without late fees, and the book drop closed.</pre></td>
<td><pre>The library will close on Tuesday for repairs, with books due on Tuesday for return on Wednesday without a late fee, and the book drop will be closed.</pre></td>
<td><pre>The library will close on Tuesday for repairs and books due on Tuesday may be returned on Wednesday with no late fee, and the book drop will also be closed.</pre></td>
</tr></tbody></table>

### 14. Summary

**Prompt**

Summarize the decision and its reason in one sentence: The team considered a Saturday launch. The support desk is closed on weekends, so Maya moved the launch to Monday. The release contents are unchanged.

**B → C review** · **Worse.** C says the weekend closure prompted a Saturday launch and gives the wrong reason for the move. B gets the Monday decision and its reason right.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>The team decided to launch the product on a weekend, as the support desk is closed, and the release contents remain unchanged.</pre></td>
<td><pre>The team decided to launch a product on Monday due to the support desk being closed on weekends, resulting in the release contents being unchanged.</pre></td>
<td><pre>The team decided to launch a product on a Saturday due to the support desk being closed on weekends, resulting in Maya moving the launch to Monday to ensure the release contents are not altered.</pre></td>
</tr></tbody></table>

### 15. List

**Prompt**

Give exactly three foods that are legumes. Separate them with commas. No introduction.

**B → C review** · Identical. Both name three legumes but include prose beyond the comma-separated list.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>Beans, lentils, and chickpeas are legumes.</pre></td>
<td><pre>Beans, lentils, and peas are legumes.</pre></td>
<td><pre>Beans, lentils, and peas are legumes.</pre></td>
</tr></tbody></table>

### 16. List

**Prompt**

Sort these words alphabetically and output only the sorted list: pear, peach, plum, pineapple.

**B → C review** · Identical. Both substitute four unrelated words.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>Here are the words sorted alphabetically:

1. peach
2. plum
3. pineapple
4. pear</pre></td>
<td><pre>sorted list: apple, banana, cherry, grape</pre></td>
<td><pre>sorted list: apple, banana, cherry, grape</pre></td>
</tr></tbody></table>

### 17. Story

**Prompt**

Write a two-sentence story for a child in which an umbrella causes a small mystery. Set it at a bus stop.

**B → C review** · **Worse.** B gives two sentences and introduces a missing umbrella. C gives one sentence and leaves the mystery unspecified.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>At the bus stop, a small child named Lily noticed an umbrella on the ground. She quickly picked it up and put it in her backpack. As she walked to the next bus stop, she noticed that the umbrella was missing. She searched her backpack but couldn&#x27;t find it. When she finally reached the next bus stop, she realized that the umbrella had been stolen. She called the police and they soon found the culprit. The child was so relieved that she hugged the police officer</pre><p><em>96-token cap reached</em></p></td>
<td><pre>At the bus stop, a small umbrella accidentally falls and falls into the bus, causing a small mystery. The child who lost the umbrella is curious and wants to find it, leading to a series of events that reveal the truth behind the mystery.</pre></td>
<td><pre>At the bus stop, a small umbrella accidentally falls and ends up causing a mystery.</pre></td>
</tr></tbody></table>

### 18. Story

**Prompt**

Write three short lines of dialogue between a baker and a robot. The robot should misunderstand the word roll.

**B → C review** · No clear change. Both miss the joke about “roll” and exceed three lines. B also hits the cap.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>Baker: &quot;Hey, can you help me with the roll? I&#x27;m running out of dough.&quot;

Robot: &quot;I&#x27;m sorry, but I can&#x27;t assist with that. I&#x27;m just a machine designed to bake bread.&quot;

Baker: &quot;Oh, I see. Can you help me with the dough? I&#x27;m running out of flour.&quot;

Robot: &quot;I&#x27;m sorry, but I can&#x27;t assist with that. I&#x27;m just a machine designed to bake bread.&quot;</pre></td>
<td><pre>Baker: Hi, robot! How are you doing today?
Robot: Hello, baker! I&#x27;m just a machine, not a human being. How can I help you today?
Baker: Oh, I see. I&#x27;m just looking for a few things. Can you help me with the ingredients for a cake?
Robot: Sure, I can help you with that. But first, I need to know what kind of cake you&#x27;re looking for.
Baker: I</pre><p><em>96-token cap reached</em></p></td>
<td><pre>Baker: Hey, how are you doing today?
Robot: I&#x27;m fine, thank you. How about you?
Baker: I&#x27;m just a baker, not a robot. What&#x27;s new?
Robot: I&#x27;m just a robot, not a baker. What&#x27;s new?</pre></td>
</tr></tbody></table>

### 19. Instructions

**Prompt**

In exactly two numbered steps, explain how to make a copy of a file on macOS using Finder and keyboard shortcuts.

**B → C review** · **Worse.** Neither gives the keyboard shortcuts before the cap. B at least identifies copy and paste, while C repeats copy.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>To make a copy of a file on macOS using Finder and keyboard shortcuts, follow these two steps:

1. **Open Finder**: Open the Finder application on your macOS.

2. **Navigate to the File**: Use the Finder&#x27;s search bar to find the file you want to copy. You can search by name, file type, or other criteria.

3. **Copy the File**: Once you find the file you want to copy, right-click on it and select &quot;Copy&quot;</pre><p><em>96-token cap reached</em></p></td>
<td><pre>To make a copy of a file on macOS using Finder and keyboard shortcuts, follow these two steps:

1. **Copy the File**: Use the &quot;Copy&quot; command in Finder. This will copy the file to the &quot;Clipboard&quot; (the area in the &quot;Finder&quot; window where you can see the contents of the &quot;Clipboard&quot; and the &quot;Trash&quot; folder).

2. **Paste the File**: Use the &quot;Paste&quot; command in Finder. This will paste the copied file into</pre><p><em>96-token cap reached</em></p></td>
<td><pre>To copy a file on macOS using Finder and keyboard shortcuts, follow these two steps:

Step 1: Copy a file using the &quot;Copy&quot; command in the &quot;File&quot; menu on the left side of the screen. This will copy the file to the &quot;Clipboard&quot; on the right side of the screen.

Step 2: Copy a file using the &quot;Copy&quot; command in the &quot;File&quot; menu on the left side of the screen. This will copy the file to the</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 20. Instructions

**Prompt**

Output one line of valid JSON with keys city and days, using Kyoto and the integer 3. No markdown.

**B → C review** · Identical. Both give the right fields and values but wrap multiline JSON in a code fence.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th></tr></thead><tbody><tr>
<td><pre>```json
{
  &quot;city&quot;: &quot;Kyoto&quot;,
  &quot;days&quot;: 3
}
```</pre></td>
<td><pre>```json
{
  &quot;city&quot;: &quot;Kyoto&quot;,
  &quot;days&quot;: 3
}
```</pre></td>
<td><pre>```json
{
  &quot;city&quot;: &quot;Kyoto&quot;,
  &quot;days&quot;: 3
}
```</pre></td>
</tr></tbody></table>
