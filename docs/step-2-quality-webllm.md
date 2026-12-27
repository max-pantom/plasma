# Pulse's smaller model against WebLLM's own model

W is WebLLM's `Qwen2.5-0.5B-Instruct-q4f16_1-MLC` run in the real engine (`@mlc-ai/web-llm` 0.2.89, Chromium, Apple GPU) on the same inputs as [the A/B/C study](step-2-quality.md). Both W and C tie the output layer to a 4-bit embedding.

- **Text prediction: C is better than W on three of four samples.** W's perplexity is 3.1% higher on WikiText-2, 10.6% higher on Spanish and 9.5% higher on Chinese. Python shows no difference (−0.4%, interval −6.4% to +5.0%).
- **Closeness to the FP16 original: C is closer on all four.** Top-1 agreement with A is 4 to 8 points higher for C, and KL from A is lower.
- **ARC-Easy: no clear difference.** W got 202/300 and C 193/300 (W − C +3.0 points, interval −2.0 to +8.3).
- **20 chat answers: no win for C.** C was clearly better on 4, clearly worse on 7, with no clear direction on 9. This is one unblinded review of a small authored set, mostly of wrong answers from a 0.5B model, so it is weak evidence.
- **`repetition_penalty` 1.1 did not measurably slow WebLLM's decode.** Penalty 1 over the default was 1.026 on p128 and 1.011 on p512, both intervals including 1. Runs vary enough that a few percent could hide.

[Machine-readable results](step-2-quality-webllm-results.json)

## Method

- WebLLM's public `LogitProcessor` receives the raw logits before `logit_bias`, penalties and temperature. It records the score and then forces the target token. Every request set `temperature` 0, `top_p` 1, `repetition_penalty` 1 and both other penalties 0.
- Text blocks go in as a raw completion of the first 128 tokens, then tokens 128 to 255 are forced and scored. Every block round-tripped to the same ids at 128, and every ARC and chat prompt tokenized to the shared ids. `usage.prompt_tokens` was checked on every request.
- Position check: for every block, A's perplexity recomputed in the browser from A's saved logits equals the value from the Python code. The A, B and C intervals here equal the published ones.
- **W runs as WebLLM ships it, with f16 computation. A, B and C ran as exact F32 in llama.cpp.** Pulse matches that F32 math within 0.0001 per logit. The comparison is therefore between engines with their models, and does not isolate quantization.
- The chat answers use neutral sampling and the study's system message. A WebLLM user on default settings gets `temperature` 0.7, `top_p` 0.8 and `repetition_penalty` 1.1, which were not measured here.
- Speed: same chat request as the locked adapter, alternating default and penalty 1, 10 runs each after a warm-up. The locked adapter was not changed. Load average was 2 to 4 during the run.

Reproduce under the shared lock, with `build/quality` from the A/B/C run:

```sh
ln -s <main checkout>/bench/step2/node_modules bench/step2/node_modules   # only if missing
export QUALITY_REF="$PWD/build/quality"
until tools/quality/heavy.sh node tools/quality/webllm-run.mjs score; do [ $? = 75 ] || break; done
tools/quality/heavy.sh node tools/quality/webllm-run.mjs speed
tools/quality/heavy.sh build/quality/venv/bin/python -I tools/quality/webllm-summarize.py "$QUALITY_REF" build/webllm-quality
```

The last command writes the results JSON and prints the tables below.

## Perplexity (A, B, C exact F32 in llama.cpp; W in WebLLM, f16)

| Corpus | A | B | C | W |
| --- | --- | --- | --- | --- |
| WikiText-2 | 18.27 [15.51, 21.55] | 20.60 [17.43, 24.40] | 21.49 [18.13, 25.51] | 22.17 [18.75, 26.19] |
| Python (MBPP) | 3.34 [2.50, 4.29] | 3.56 [2.67, 4.57] | 3.63 [2.71, 4.68] | 3.62 [2.71, 4.68] |
| Spanish (FLORES) | 14.22 [12.26, 16.26] | 16.48 [13.63, 19.48] | 17.43 [14.24, 20.88] | 19.28 [16.58, 22.13] |
| Chinese (FLORES) | 28.85 [22.93, 36.97] | 32.42 [25.55, 41.73] | 34.40 [27.08, 44.43] | 37.67 [29.01, 48.59] |

| Corpus | W vs C PPL (%) | W vs B PPL (%) |
| --- | --- | --- |
| WikiText-2 | +3.13 [+1.05, +5.23] | +7.59 [+5.43, +9.83] |
| Python (MBPP) | -0.39 [-6.40, +4.97] | +1.51 [-3.56, +6.26] |
| Spanish (FLORES) | +10.63 [+3.02, +19.20] | +17.04 [+10.14, +24.69] |
| Chinese (FLORES) | +9.50 [+3.84, +16.89] | +16.21 [+9.25, +24.67] |

## Closeness to A

| Corpus | Top-1 B (%) | Top-1 C (%) | Top-1 W (%) | W − C (pp) | W − B (pp) |
| --- | --- | --- | --- | --- | --- |
| WikiText-2 | 82.5 [81.4, 83.6] | 78.2 [76.9, 79.5] | 72.6 [70.9, 74.2] | -5.6 [-7.0, -4.2] | -9.9 [-11.4, -8.4] |
| Python (MBPP) | 91.2 [89.4, 93.2] | 89.0 [87.6, 90.5] | 84.3 [81.2, 87.7] | -4.7 [-7.2, -2.0] | -6.9 [-9.0, -4.7] |
| Spanish (FLORES) | 79.2 [76.7, 81.0] | 72.5 [68.5, 75.5] | 64.3 [60.8, 67.6] | -8.2 [-11.0, -5.5] | -14.9 [-17.7, -12.1] |
| Chinese (FLORES) | 79.1 [77.3, 81.0] | 73.1 [70.8, 75.2] | 68.8 [65.8, 71.9] | -4.3 [-7.9, -0.9] | -10.3 [-13.6, -7.4] |

| Corpus | KL A→B | KL A→C | KL A→W | W − C | W − B |
| --- | --- | --- | --- | --- | --- |
| WikiText-2 | 0.1209 [0.1133, 0.1288] | 0.1619 [0.1526, 0.1715] | 0.2554 [0.2413, 0.2703] | +0.0935 [+0.0858, +0.1017] | +0.1345 [+0.1253, +0.1443] |
| Python (MBPP) | 0.0716 [0.0582, 0.0876] | 0.0986 [0.0787, 0.1207] | 0.1619 [0.1414, 0.1774] | +0.0633 [+0.0509, +0.0738] | +0.0903 [+0.0776, +0.1014] |
| Spanish (FLORES) | 0.1314 [0.1202, 0.1427] | 0.1799 [0.1670, 0.1930] | 0.3113 [0.2913, 0.3333] | +0.1314 [+0.1156, +0.1493] | +0.1799 [+0.1636, +0.1984] |
| Chinese (FLORES) | 0.1245 [0.1074, 0.1396] | 0.1681 [0.1521, 0.1831] | 0.2814 [0.2565, 0.3035] | +0.1133 [+0.0956, +0.1305] | +0.1569 [+0.1410, +0.1719] |

## ARC-Easy

| Model | Correct / 300 | Accuracy (%) |
| --- | --- | --- |
| A | 221 | 73.7 [68.7, 78.7] |
| B | 195 | 65.0 [59.7, 70.3] |
| C | 193 | 64.3 [58.7, 69.7] |
| W | 202 | 67.3 [62.0, 72.3] |

| Comparison | Accuracy change (pp) | Only W correct | Only the other correct |
| --- | --- | --- | --- |
| W-A | -6.33 [-11.00, -2.00] | 15 | 34 |
| W-B | +2.33 [-3.00, +7.67] | 36 | 29 |
| W-C | +3.00 [-2.00, +8.33] | 36 | 27 |

## WebLLM decode speed: repetition_penalty 1 over shipped 1.1

| Workload | Metric | Runs each | Default tok/s (median) | Penalty 1 tok/s (median) | Ratio |
| --- | --- | --- | --- | --- | --- |
| p128 | selfTps | 10 | 77.6 | 78.4 | 1.026 [0.987, 1.064] |
| p128 | wallTps | 10 | 77.1 | 77.8 | 1.027 [0.988, 1.063] |
| p512 | selfTps | 10 | 69.0 | 68.5 | 1.011 [0.957, 1.077] |
| p512 | wallTps | 10 | 68.6 | 68.1 | 1.012 [0.957, 1.080] |

## All 20 greedy chat answers

Token-for-token matches with W: {'A': 1, 'B': 0, 'C': 0}. 96-token cap hits: {'A': 6, 'B': 6, 'C': 6, 'W': 5}.

### 1. Fact

**Prompt**

Which organ produces insulin in humans? Answer in one sentence.

**C against W** · **Better.** Both name the pancreas; W invents the “islets of Langerini”.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>Insulin is produced by the pancreas, specifically in the beta cells of the islets of Langerhans.</pre></td>
<td><pre>The organ that produces insulin in humans is the pancreas. The pancreas is a complex organ located in the abdomen, responsible for producing digestive juices, including enzymes and bile, as well as hormones such as insulin, glucagon, and pancreatic juice.</pre></td>
<td><pre>The organ that produces insulin in humans is the pancreas.</pre></td>
<td><pre>Insulin is produced by the pancreas, specifically by the beta cells that are found in the islets of Langerini.</pre></td>
</tr></tbody></table>

### 2. Fact

**Prompt**

Which planet has the shortest day in our solar system? Give only its name.

**C against W** · No clear direction. Both are wrong (the answer is Jupiter).

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>Japetus</pre></td>
<td><pre>Mars</pre></td>
<td><pre>Mars</pre></td>
<td><pre>Mercury</pre></td>
</tr></tbody></table>

### 3. Fact

**Prompt**

Who wrote Things Fall Apart? Give the author's name and country of birth.

**C against W** · **Worse.** W spells Achebe correctly. C misspells the name. Both give a wrong birth year.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>The author of &quot;Things Fall Apart&quot; is Chinua Achebe, and he was born in 1930 in Igbo-Owoni, Nigeria.</pre></td>
<td><pre>The author of &quot;Things Fall Apart&quot; is Chinua Achech, and he was born in 1938 in Nigeria. &quot;Things Fall Apart&quot; is a novel by Chinua Achech, published in 1960. The book is a powerful exploration of the social and cultural changes that occur in a community over time, and it has been widely acclaimed for its vivid portrayal of the African American experience.</pre></td>
<td><pre>The author of &quot;Things Fall Apart&quot; is Chinua Achech, and he was born in 1938 in Nigeria. &quot;Things Fall Apart&quot; is a novel written by Chinua Achech, which was published in 1960. The book is a powerful exploration of colonialism and its impact on African societies, as well as the struggle for freedom and independence.</pre></td>
<td><pre>The author of &quot;Things Fall Apart&quot; is Chinua Achebe, who was born on February 1, 1942, in Okapi, Nigeria.</pre></td>
</tr></tbody></table>

### 4. Math

**Prompt**

A train leaves at 14:35 and takes 1 hour 47 minutes. When does it arrive? Show the calculation.

**C against W** · No clear direction. Both hit the cap before giving 16:22.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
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
<td><pre>To determine when the train arrives, we need to calculate the total travel time from the departure time to the arrival time. Here are the steps:

1. Identify the departure time and the duration of travel.
   - Departure time: 14:35
   - Travel duration: 1 hour 47 minutes

2. Convert the travel duration into minutes since the departure time.
   - Since 1 hour is 60 minutes, 1 hour&#32;</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 5. Math

**Prompt**

A $48 item is discounted by 25%, then taxed at 10% on the discounted price. What is the final price?

**C against W** · No clear direction. Both hit the cap before giving $39.60.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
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
<td><pre>To find the final price after a 25% discount and then a 10% tax on the discounted price, we need to follow these steps:

1. Calculate the discounted price after the 25% discount.
2. Calculate the final price after the 10% tax on the discounted price.

Let&#x27;s start with the first step:

1. Calculate the discounted price:
   \[
   \text{Discounted Price} = \text{Original Price</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 6. Math

**Prompt**

Find all integer solutions of x² = 49. Give only the solutions.

**C against W** · **Worse.** W gives 7 and −7. C hits the cap without any solution.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>The integer solutions of \( x^2 = 49 \) are \( x = 7 \) and \( x = -7 \).</pre></td>
<td><pre>To find all integer solutions of the equation \(x^2 = 49\), we need to determine the values of \(x\) that satisfy this equation. Let&#x27;s go through the steps:

1. **Understand the equation**: The equation \(x^2 = 49\) means that \(x\) is a number whose square is 49. This implies that \(x\) can be either positive or negative, because the square of a number is positive if</pre><p><em>96-token cap reached</em></p></td>
<td><pre>To find all integer solutions of the equation \(x^2 = 49\), we need to determine all possible values of \(x\) that satisfy this equation. Let&#x27;s go through the steps:

1. **Identify the equation**: The equation is \(x^2 = 49\).
2. **Set up the equation**: We need to solve for \(x\).
3. **Solve for \(x\)**: We can solve this equation by</pre><p><em>96-token cap reached</em></p></td>
<td><pre>The integer solutions of the equation \( x^2 = 49 \) are \( x = 7 \) and \( x = -7 \).</pre></td>
</tr></tbody></table>

### 7. Code

**Prompt**

Write a Python function that returns the first repeated item in a list, or None. Ignore items after the first repeat. Return code only.

**C against W** · **Better.** C's function is correct (code block left open). W's compares each item with itself and returns an index.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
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
<td><pre>```python
def find_first_repeated_item(lst):
    &quot;&quot;&quot;
    Find the first item in the list that is repeated and return the index of this item.
    If there is no repeated item, return None.
    &quot;&quot;&quot;
    for i, item in enumerate(lst):
        if i == 0:
            continue
        if lst[i] == item:
            return i
    return None
```

This function iterates through the list, checking for the first item that</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 8. Code

**Prompt**

Write a JavaScript function that returns true exactly when a string is empty or contains only whitespace. Return code only.

**C against W** · No clear direction. Both functions are correct.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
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
<td><pre>```javascript
function isEmptyOrWhitespace(str) {
    return str === &quot;&quot; || str.trim() === &quot;&quot;;
}
```</pre></td>
</tr></tbody></table>

### 9. Code

**Prompt**

What does this Python expression return? Explain why in one sentence. [n*n for n in range(5) if n % 2 == 0]

**C against W** · **Worse.** W keeps to one sentence; C runs to the cap. Neither gives [0, 4, 16].

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>The Python expression [n*n for n in range(5) if n % 2 == 0] returns a list of squares of even numbers from 0 to 4. The expression checks if a number is even by using the condition n % 2 == 0, and if it is, it multiplies the number by itself to get the square. The result is a list of squares of even numbers, which in this case is [0, 4,</pre><p><em>96-token cap reached</em></p></td>
<td><pre>The Python expression [n*n for n in range(5) if n % 2 == 0] returns a list of squares of even numbers from 0 to 4. The reason is that the expression is iterating over the range of numbers from 0 to 4, and for each number n, it checks if n is even by using the condition n % 2 == 0. If the condition is true, the number n is squared. The result is</pre><p><em>96-token cap reached</em></p></td>
<td><pre>The Python expression [n*n for n in range(5) if n % 2 == 0] returns a list of squares of even numbers from 0 to 4. The reason is that the expression iterates over the range of numbers from 0 to 4, and for each number n, it calculates n squared and checks if n is even (i.e., divisible by 2). The condition [n % 2 == 0] is used to</pre><p><em>96-token cap reached</em></p></td>
<td><pre>The Python expression [n*n for n in range(5) if n % 2 == 0] returns a list of the squares of the even numbers from 0 to 4.</pre></td>
</tr></tbody></table>

### 10. Translation

**Prompt**

Translate to Spanish: Although it was raining, we walked to the market.

**C against W** · **Worse.** W keeps the walking, with broken grammar. C loses it and adds a preamble.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>Pero estaba lloviendo, nos dirigimos a la mercado.</pre></td>
<td><pre>Pero, aunque estaba lloviendo, caminamos a la market.</pre></td>
<td><pre>¡Claro! Aquí está la traducción al español:

&quot;Sin embargo, fue llovizante, nos llevamos a la tienda.&quot;</pre></td>
<td><pre>Era llover, pero caminamos a la tienda.</pre></td>
</tr></tbody></table>

### 11. Translation

**Prompt**

Translate to English: 请把窗户关上，外面太吵了。

**C against W** · No clear direction. C repeats “shut”; the meaning is the same.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>Please close the window, the noise is too loud outside.</pre></td>
<td><pre>Please shut the window, the noise is too loud outside.</pre></td>
<td><pre>Please shut the window shut, the noise is too loud outside.</pre></td>
<td><pre>Please close the window, the noise outside is too loud.</pre></td>
</tr></tbody></table>

### 12. Multilingual

**Prompt**

用两句话解释月亮为什么看起来会改变形状。

**C against W** · No clear direction. Both explanations are wrong and use one sentence instead of two.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>月亮的形状在不同时间、不同地点和不同条件下会发生变化，这是由于月球绕地球公转和自转的自然现象。</pre></td>
<td><pre>月亮的形状会随着地球公转和月球自转而不断变化。</pre></td>
<td><pre>月亮的形状在不同时间、不同地点会有所变化，这是由于月球绕地球公转和公转轨道的形状变化所导致的。</pre></td>
<td><pre>月亮看起来会改变形状，是因为地球围绕太阳的运动。</pre></td>
</tr></tbody></table>

### 13. Summary

**Prompt**

Summarize in one sentence: The library will close on Tuesday for repairs. Books due on Tuesday may be returned on Wednesday with no late fee. The book drop will also be closed.

**C against W** · **Better.** C keeps all three facts. W moves the book-drop closure to Wednesday.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>The library will close on Tuesday for repairs, with books due returned on Wednesday without late fees, and the book drop closed.</pre></td>
<td><pre>The library will close on Tuesday for repairs, with books due on Tuesday for return on Wednesday without a late fee, and the book drop will be closed.</pre></td>
<td><pre>The library will close on Tuesday for repairs and books due on Tuesday may be returned on Wednesday with no late fee, and the book drop will also be closed.</pre></td>
<td><pre>The library will close on Tuesday for repairs, and books on Tuesday may be returned with no late fees, but the book drop will be closed on Wednesday.</pre></td>
</tr></tbody></table>

### 14. Summary

**Prompt**

Summarize the decision and its reason in one sentence: The team considered a Saturday launch. The support desk is closed on weekends, so Maya moved the launch to Monday. The release contents are unchanged.

**C against W** · **Worse.** W gives the right decision and reason. C says Saturday was chosen.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>The team decided to launch the product on a weekend, as the support desk is closed, and the release contents remain unchanged.</pre></td>
<td><pre>The team decided to launch a product on Monday due to the support desk being closed on weekends, resulting in the release contents being unchanged.</pre></td>
<td><pre>The team decided to launch a product on a Saturday due to the support desk being closed on weekends, resulting in Maya moving the launch to Monday to ensure the release contents are not altered.</pre></td>
<td><pre>The team decided to launch on a Monday due to the support desk being closed on weekends, and Maya moved the launch to Monday to avoid the support desk being closed on that day.</pre></td>
</tr></tbody></table>

### 15. List

**Prompt**

Give exactly three foods that are legumes. Separate them with commas. No introduction.

**C against W** · No clear direction. Both name three legumes and add prose.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>Beans, lentils, and chickpeas are legumes.</pre></td>
<td><pre>Beans, lentils, and peas are legumes.</pre></td>
<td><pre>Beans, lentils, and peas are legumes.</pre></td>
<td><pre>Beans, lentils, and chickpeas are legumes.</pre></td>
</tr></tbody></table>

### 16. List

**Prompt**

Sort these words alphabetically and output only the sorted list: pear, peach, plum, pineapple.

**C against W** · **Worse.** Both orders are wrong or irrelevant, but W uses the given words. C outputs four unrelated words.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>Here are the words sorted alphabetically:

1. peach
2. plum
3. pineapple
4. pear</pre></td>
<td><pre>sorted list: apple, banana, cherry, grape</pre></td>
<td><pre>sorted list: apple, banana, cherry, grape</pre></td>
<td><pre>Here is the sorted list of the words alphabetically:&#32;
1. pineapple
2. plum
3. pear
4. peach</pre></td>
</tr></tbody></table>

### 17. Story

**Prompt**

Write a two-sentence story for a child in which an umbrella causes a small mystery. Set it at a bus stop.

**C against W** · No clear direction. C gives one thin sentence; W rambles past two sentences into the cap.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
<td><pre>At the bus stop, a small child named Lily noticed an umbrella on the ground. She quickly picked it up and put it in her backpack. As she walked to the next bus stop, she noticed that the umbrella was missing. She searched her backpack but couldn&#x27;t find it. When she finally reached the next bus stop, she realized that the umbrella had been stolen. She called the police and they soon found the culprit. The child was so relieved that she hugged the police officer</pre><p><em>96-token cap reached</em></p></td>
<td><pre>At the bus stop, a small umbrella accidentally falls and falls into the bus, causing a small mystery. The child who lost the umbrella is curious and wants to find it, leading to a series of events that reveal the truth behind the mystery.</pre></td>
<td><pre>At the bus stop, a small umbrella accidentally falls and ends up causing a mystery.</pre></td>
<td><pre>Once upon a time, in a small town, there was a bus stop where people waited for their buses. One day, a young girl named Lily was walking along the street when she saw an umbrella. She saw it because she was looking for a place to park her bike, but she didn&#x27;t realize that the umbrella was there. As she walked, she saw a man who was walking his bike, and she saw the umbrella falling to the ground. She couldn&#x27;t help but</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 18. Story

**Prompt**

Write three short lines of dialogue between a baker and a robot. The robot should misunderstand the word roll.

**C against W** · No clear direction. Neither writes three lines with a real misunderstanding of “roll”.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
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
<td><pre>Baker: Hey, robot! How are you today? I&#x27;m baking some cookies for you.

Robot: Oh, I&#x27;m sorry, I don&#x27;t understand the word &#x27;roll&#x27;. Could you repeat what you said? I&#x27;m confused too.

Baker: I&#x27;m sorry, I&#x27;m confused too. I&#x27;m baking cookies for you, and I&#x27;m not sure what you mean by &#x27;roll&#x27;. Could you repeat what you said? I&#x27;m confused too.</pre></td>
</tr></tbody></table>

### 19. Instructions

**Prompt**

In exactly two numbered steps, explain how to make a copy of a file on macOS using Finder and keyboard shortcuts.

**C against W** · **Better.** Neither gives the shortcuts. C keeps to two steps; W invents key combinations over four or more.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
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
<td><pre>To copy a file from Finder on macOS using the keyboard shortcuts, follow these steps:

1. **Press and hold the Command (⌘) and Control (⌋) keys on your keyboard to bring up the Finder window.**

2. **Press and hold the Command (⌘) key to bring up the File menu.**

3. **Press and hold the Command (⌘) and Control (⌋) keys to bring up the Clipboard menu.**

4. **Press</pre><p><em>96-token cap reached</em></p></td>
</tr></tbody></table>

### 20. Instructions

**Prompt**

Output one line of valid JSON with keys city and days, using Kyoto and the integer 3. No markdown.

**C against W** · **Worse.** W obeys “no Markdown”. C wraps the JSON in a code fence. Neither uses one line.

<table><thead><tr><th>A · FP16</th><th>B · separate output</th><th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>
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
<td><pre>{
  &quot;city&quot;: &quot;Kyoto&quot;,
  &quot;days&quot;: 3
}</pre></td>
</tr></tbody></table>
