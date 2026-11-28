## 06 MoE Router chapter, why is it said that “the mistake traditional beginners easily make is to select the Top-K logits first and then do Softmax”? Whether you select Top K first or select it afterwards, both take the first K values and then finally do Softmax normalization on the probabilities of these K values, so theoretically the probability weights are consistent, aren't they

### Round 1 Discussion

#### Q1: I didn't really understand the large model's explanation; after a few rounds of conversation it felt like the more I asked, the more off it got. softmax cannot change the magnitude relationships, and in the end it just takes the highest K, so why is it said that doing topK first would lead to “completely ignoring the relative information carried by the experts that were not selected (even if the probability is extremely low)”? If you do softmax first and then topK, aren't you also only taking the information of K experts?


#### A1:  Without doing softmax, where would the probability values that sum to 1 come from,

#### A2: That is, taking k options and then doing softmax on the rest causes the final probabilities to change (yes, it is equivalent to throwing away a large batch before even sorting)

#### A3: Those options outside topk, even though they were not used, objectively exist and have affected the probability values of the other options




### Round 2 Discussion

#### Q2: Is it because the gradient of the gate gets cut off that you cannot do Top K first and then Softmax? For example, if you select the Top K first and then do Softmax, for the experts that are not selected, their logits do not participate in the computation in this step, so the gradient obtained is 0, which makes it impossible to update the weights of the links to most experts in the gate, I gave both the long-tail one and this relatively more balanced one, and the results I computed seem to be basically the same

#### A4： I think the problem is: whether those few moe that were not selected affect the final weight distribution. If you select first, they do not participate in the final distribution; if you softmax first and then select, then they do participate

#### A5: In many MoE implementations, it is more recommended to do Softmax over all Experts first and then Top-k, because this makes it easier to obtain global Router probabilities, for use in weighting, Load Balancing, and training-stability analysis. -- gpt5.5's summary


#### A6：One reason is what you said, that the experts that were not selected do not get their weights updated, and another reason is what I just said: the normalization that the tutorial says still happens for balancing occurs after the full softmax, and the gradient will flow along the original softmax to all experts, so the softmax values of the top-k experts are not consistent


#### Q3: I didn't quite understand how this step's conclusion was reached: so the softmax values of the top-k experts are not consistent

#### A7: You get the same weights because you normalized again, but what is propagated in backpropagation is the one from before normalizing again