# Predictability and controllability in Gram-VLA

[rus version](README.ru.md) · [Measurements and methods](evidence/) · [Analysis script](summarize.py) · [Gram-VLA](../../README.md)

*Exploratory research note · Synthetic target selection · Follow-up to [paper v1.7](../../paper/main.pdf)*

**Can a model's response to an internal intervention become easier to predict while the resulting action moves farther from the goal?** We saw this pattern when we fully replaced the instruction token after block 2 with ordinary attention. Compared with the semicircular head, the parabolic head reduced relative prediction error by **51.9%** and increased error in the requested change of action by **33.7%**. Both effects had the same direction across all eight scene splits.

The result concerns one way of intervening. Whether a different change to the same token could reach the goal at the same cost remains open.

## What changed inside the model?

A robot and two objects are represented by coordinates. Instruction A asks the robot to move toward the first object, B toward the second. Each motor head produces a probability distribution over 33 bins per axis. The expected coordinates give the action.

We trained paired models with two fixed rank-two codes. **C2** places the bins on a semicircle. **Q0.25** places them on a parabola with coordinates proportional to $(-a,-0.25a^2)$ for bin value $a$. The two code tables have the same total energy after centering. Models within each pair share training scenes, initial transformer weights and minibatch order.

For the same scene, we run the model up to block 2 with each instruction. Starting from A, we replace the hidden state of the instruction token with

$$
h_{\alpha}=h_A+\alpha(h_B-h_A).
$$

The other three token states stay as they were under A. At $\alpha=1$ we copy the entire B instruction token. With ordinary attention, information about A can already be present in the other tokens. This gives the model a different input to its last two blocks than switching the instruction to B at the start.

## Two errors, two questions

Let $D$ be the measured change in action, $\widehat D$ its prediction using a mean Jacobian estimated on separate scenes, and $G$ the requested change. For a fraction $\alpha$ we set $G=\alpha(a_B^\star-a_A^\star)$ using the two correct actions. The intermediate targets are an evaluation choice. The model trains on A and B.

| Question | Measurement |
|---|---|
| How well did we predict the response to this patch? | $E_{\mathrm{pred}}=\lVert D-\widehat D\rVert_2/\lVert D\rVert_2$ |
| How closely did this patch produce the requested shift? | $E_{\mathrm{goal}}=\lVert D-G\rVert_2/\lVert G\rVert_2$ |

We stack both axes and all test scenes before taking norms. A model that moves four units when ten were requested, exactly as predicted, has zero prediction error and 60% target-shift error.

![Across eight scene splits, the parabolic head has lower prediction error and higher target-shift error at a full instruction patch.](patching.png)

*E9, A → B with ordinary attention. Blue circles show prediction error. Orange diamonds show target-shift error. Each value compares Q0.25 with C2. Panel A summarizes eight splits. Each row of panel B summarizes three paired initializations.*

| Patch fraction | Prediction error, Q0.25 / C2 | Target-shift error, Q0.25 / C2 | Response RMS, Q0.25 / C2 |
|---:|---:|---:|---:|
| 10% | 0.623 | 1.003 | 0.997 |
| 50% | 0.543 | 1.132 | 0.849 |
| 100% | 0.481 | 1.337 | 0.745 |

At full replacement, both relative and absolute prediction errors fell in **24 of 24 pairs**. Target-shift error rose in **23 of 24**. When we include the initial action error and measure distance to the correct B command, that endpoint error rose in **24 of 24**. The weaker response is one possible reason for missing the target. The same contrast appeared in all 15 pairs of an earlier [full-patch comparison](evidence/e4.csv).

## When does the pattern change?

- **Change the information available to the patch.** In [E9](evidence/e9.csv) we also trained both heads with a mask that prevents the coordinate tokens from reading the instruction in blocks 1 and 2. For a 10% patch, the Q0.25 / C2 ratios were 0.561 for prediction error and 0.743 for target-shift error. Both improved. Under this mask a full patch reproduces the model's B output by construction. Retraining allowed the models to adapt to the mask.
- **Change the patch size.** In [E9c](evidence/e9c.csv) we kept the desired shift at 10% and calibrated the patch fraction on labeled validation scenes. With ordinary attention, the fitted fractions were about 22%. Target-shift error fell by 52% for C2 and 46% for Q0.25. Absolute prediction RMSE more than doubled for both. These larger interventions cost more.
- **Change only the prediction method.** In [E11](evidence/e11.csv) we predicted a logit change and evaluated the original softmax head at the predicted logits. At 10% replacement this improved the forecast in all 75 models. Each comparison used exactly the same measured action. The gain ranged from 4% to 60% across the five head families.

## The open question is reachability

A failed patch tells us about the chosen direction. To test control of the action through this token, we need to ask how close **any allowed perturbation** can get. For one scene, let $f$ be the rest of the frozen network with the other tokens fixed, $y$ the desired action, and $b$ the allowed perturbation norm.

$$
R(b,y)=\min_{\lVert\delta\rVert_2\leq b}
\lVert f(h_A+\delta)-y\rVert_2.
$$

**Proposed experiment.** Sweep a common set of budgets. Compare a scaled instruction patch, a direction derived from the local Jacobian and a constrained numerical search through the full nonlinear network. Test two targets separately. The model's ordinary B output measures whether the token can reproduce a behavior the model already has. The correct B action additionally tests policy accuracy.

If a different direction succeeds at the same budget, the original patch missed a reachable target. A failed numerical search supplies only an upper bound on the minimum error. Establishing inaccessibility would require a lower bound.

These results concern a synthetic coordinate task, one intervention site and specific predictors. They do not establish a universal trade-off or a loss of controllability in vision-based robots. The full-patch contrast was a secondary analysis in E9. See [study design, limitations and reproduction](evidence/) for the original primary comparison and the run-level data.
