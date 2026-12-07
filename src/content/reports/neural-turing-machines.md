---
title: "Neural Turing Machines: Reports and Discussions"
description: "Copy-task experiments on Neural Turing Machines, including addressing, parameter constraints and generalization."
---

In this file we will report on the implementation of the Neural Turing Machine (NTM) as described in *[Neural Turing Machines](https://arxiv.org/abs/1410.5401)*. The goal is
to better understand attention and memory augmented networks, and the difficulties encountered
when training them. This report will be divided into $3$ main parts, as follows:

1.   **Filling in the Gaps:** Here we will attempt to cover some missing details of the paper.
2.   **Report:** Here we will report on the followings:
     *  **(a)** The total number of parameters for each model
     *  **(b)** Hyper-parameter values
     *  **(c)** Generalization of the models to longer sequences
     *  **(d)** Visualizing the read and write heads/attention
     *  **(e)** Understanding the shift operator
3.   **Discussion:** Here we will discuss the difficulties we have encountered during this task and the improvements that can be done for further work on this topic. We will also provide some analysis of the data we observed.

## 1. Filling in the gaps
In this section we will attempt to provide details on the followings:

1.   **Parameter Constraints:** Describing how we have constrained the output of the controller at each time step to satisfy the constraints on their parameters.
2.   **Dependencies:** Describing the dependencies between: $x_t$, $M_{t-1}$, $M_t$, $r_{t-1}$, $r_t$, $e_t$, $a_t$, and $o_t$

### 1.1 Parameter constraints
At each time step the controller produces five addressing parameters. The paper specifies their ranges; the last column shows our choices for satisfying them.

<div class="report-table stack-table">

**Addressing parameters: constraints and implementation**

| Parameter | Required range | Transformation used here |
| --- | --- | --- |
| **$g$** | $g\in(0,1)$ | Sigmoid: $g=\sigma(\hat{g})$ |
| **$\gamma$** | At least $1$ | $\gamma=\mathrm{log}(\exp(\hat{\gamma})+1)+1$, approaching $1$ for very negative inputs |
| **$s$** | Normalized distribution over allowable integer shifts | $\mathrm{softmax}$ over the shifts, one option suggested by the paper |
| **$\beta$** | $\beta \in (0,\infty)$ | $\beta=\exp(\hat{\beta})$, so $\beta>0$ |
| **$k$** | Unconstrained, $k\in \mathbb{R}^M$ | Identity: $k=\hat{k}$ |

</div>

A bounded key might suffice for binary copying. We left the key unconstrained to keep the implementation general.

### 1.2 Dependencies
In this section, we will show how we think the followings are dependent on each other.
* The input $x_t$
* The memory $M_{t-1}$ and $M_t$
* The output of the read head $r_{t-1}$ and $r_t$
* The erase and add vectors $e_t$ and $a_t$
* The output of the controller $o_t$

We will do this via the below diagram. Here $x$ represents **input** and $h_t$ is the **head vector** containing $(k_t,\beta_t,g_t,s_t,\gamma_t)$. In this diagram if $B$ is dependent on $A$ then there is an arrow from $A$ to $B$. Note that in the paper *[Neural Turing Machines](https://arxiv.org/abs/1410.5401)* the dependencies are described as follows:

<div class="report-table stack-table">

**Dependencies by operation**

| Operation | As described in the paper | Used in our diagram |
| --- | --- | --- |
| **Read** | $w_t,M_t\to r_t \ (1)$ | $w_{t-1},M_{t-1}\to r_t \ (1)$ |
| **Write memory** | $M_{t-1},w_t,a_t,e_t\to M_t \ (2)$ | $M_{t-1},w_{t-1},a_t,e_t\to M_t \ (2)$ |
| **Compute weights** | $h_t,M_t,w_{t-1}\to w_t \ (3)$ | $h_t,M_t,w_{t-1}\to w_t \ (3)$ |

</div>

On the left, relation $(3)$ needs $M_t$ to produce $w_t$, while relation $(2)$ needs $w_t$ to produce $M_t$. The diagram uses the right-hand indices to avoid that circular dependency.

<details><summary>Show the image display call</summary>

```python
Image('depGraph_exp.jpg')
```

</details>

**Output**

<figure id="figure-1">
<a href="/assets/img/reports/neural-turing-machines/figure-01.webp"><img class="responsive-img" src="/assets/img/reports/neural-turing-machines/figure-01.webp" width="649" height="238" alt="Directed dependency graph linking the controller, memory, read and write heads." loading="lazy" decoding="async"></a>
<figcaption>An arrow points from a dependency to the quantity that uses it.</figcaption>
</figure>

## 2. Report
As mentioned before, in this section we will report on our findings for the followings:

### (a) The total number of parameters for each model
This is a report on the total number of parameters of all the models, including the baseline.

We gathered the information presented in this section from the summary command executed in the file titled **Neural Turing Machines: Implementation** sections:

*   Running NTM with LSTM
*   Running NTM with Feedforward
*   Running LSTM

The result is as follows:

<div class="report-table">

**Parameter counts for the copy-task models**

| Model | Total number of parameters |
| --- | ---: |
| **LSTM-NTM** | 62,201 |
| **Feedforward-NTM** | 13,201 |
| **LSTM** | 47,960 |

</div>

### (b) Hyper-parameter values
We experimented with a large set of candidates to choose our hyper-parameters from. We found out a few suitable candidates for our tasks which worked well across all our methods. Below we are providing the hyper-parameters we eventually used.

<div class="report-table parameter-table">

**Training settings by model**

| Parameter | LSTM-NTM | Feedforward-NTM | LSTM |
| --- | ---: | ---: | ---: |
| **Learning rate** | 0.01 | 0.01 | 0.001 |
| **Learning rate decay** | 0.5 | 0.5 | 0.5 |
| **Batch size** | 100 | 100 | 100 |
| **Optimizer** | Stochastic Gradient Descent | Stochastic Gradient Descent | Adam |
| **Activation function** | Softmax | Softmax | Softmax |
| **Maximum gradient norm** | 10 | 10 | 10 |

</div>

* Note: In order to eliminate other hyper-parameter values and to pick the best ones for our tasks, we only let each model to progress for $200$ epochs, we observed that the loss curve decreases towards $0$. We then picked the values for which the loss curve better approached zero. The main reason we did not let our models to be trained passed $200$ epochs was purely due to our limited computational resources. We will discuss these issues further in the **Discussion** section.

### (c) Generalization of the models to longer sequences
One of the benefits of the NTM over a vanilla LSTM is the ability to learn a simple algorithm that generalize to larger sequences. We tested our models on sequences of $T\in\{10,20,30,\dots,100\}$, with $20$ different inputs for each $T$.

We expected the NTMs to generalize better to longer sequences. The vanilla LSTM has no external memory for the copy task, so retaining the input should become harder as the sequence grows. We expected a smaller increase in cost for the two NTM controllers.

The training budget matters to this comparison. With only $200$ epochs, the faster-learning LSTM-NTM had an advantage over the feedforward controller. The two NTMs might perform more similarly after convergence; we did not have the resources to test that expectation beyond $200$ epochs.

To get a sense of convergence of these models we can reference to the paper *[Neural Turing Machines](https://arxiv.org/abs/1410.5401)*, there we can see that the convergence for the LSTM-NTM and Feedforward-NTM happens around $10,000$ and $50,000$ epochs respectively.

Below is the plot of average loss vs $T$ found within our experiments:

<details><summary>Show the image display call</summary>

```python
Image("avg_loss.png")
```

</details>

**Output**

<figure id="figure-2">
<a href="/assets/img/reports/neural-turing-machines/figure-02.webp"><img class="responsive-img" src="/assets/img/reports/neural-turing-machines/figure-02.webp" width="640" height="480" alt="Average copy-task loss versus input sequence length for the three models." loading="lazy" decoding="async"></a>
<figcaption>Copy-task loss as input sequences get longer.</figcaption>
</figure>

As we have expected there is a huge difference between the loss of the vanilla LSTM and the NTM methods. We can also observe that there is a wide variance in the cost resulted form the vanilla LSTM method, as opposed to almost stationary cost values of the NTM methods. As discussed above this difference is due to the lack of the memory of the vanilla LSTM in comparison to the NTM methods. Note that as we have predicted the NTM methods perform well robust under the variant of the input size, keeping the loss almost stationary. If we also look well we can notice that for most parts LSTM-NTM performs slightly better than the Feedforward-NTM due to the reasons mentioned before.

### (d) Visualizing the read and write heads/attention
We can visualize the read and write heads to get an idea of what algorithm is learned for the task. We first would like to take a look at the write and read head/attention provided by the paper *[Neural Turing Machines](https://arxiv.org/abs/1410.5401)*:

<div class="report-pair" role="group" aria-label="Published and experimental attention maps">
<div>

<details><summary>Show the image display call</summary>

```python
Image('paper_rw.jpg')
```

</details>

**Output**

<figure id="figure-3">
<a href="/assets/img/reports/neural-turing-machines/figure-03.webp"><img class="responsive-img" src="/assets/img/reports/neural-turing-machines/figure-03.webp" width="579" height="278" alt="Read and write attention over memory locations in the original Neural Turing Machines paper." loading="lazy" decoding="async"></a>
<figcaption>Published reference: read and write weights from Graves, Wayne and Danihelka.</figcaption>
</figure>
</div>
<div>

<details><summary>Show the image display call</summary>

```python
Image("exp_rw.jpg")
```

</details>

**Output**

<figure id="figure-4">
<a href="/assets/img/reports/neural-turing-machines/figure-04.webp"><img class="responsive-img" src="/assets/img/reports/neural-turing-machines/figure-04.webp" width="640" height="480" alt="Read and write attention of the trained LSTM-NTM for a length-ten copy task." loading="lazy" decoding="async"></a>
<figcaption>This experiment: LSTM-NTM, length 10, trained for 200 epochs.</figcaption>
</figure>
</div>
</div>

The published example first writes the input sequence and then reads it back. We looked for that order in our LSTM-NTM at $T=10$. The panels do not represent identical training conditions.

After $200$ epochs our model reproduced the write-then-read pattern most clearly for the first few bits, marked by red circles. Look just beyond the circles: the bright diagonals continue in gray in both maps. The model still writes and reads at corresponding locations, but with less attention.

We expected additional training to extend the bright diagonal through all $10$ positions. That is a prediction, not a result of this run.

### (e) Understanding the shift operator
In this section we will discuss the relationship between the shift operator and convolutions. We will also modify the code-base so that the shift operator only allows forward shifts. we will show the snippet of code before and after the modification.

The shift operator defined in this setting is basically a convolution, if one knows what convolution is. In this discrete setting convolution is the sum of the point-wise multiplication of two vectors. Equation $[8]$ of the paper *[Neural Turing Machines](https://arxiv.org/abs/1410.5401)* depicts the said definition, hence the shift operator suggested in this setting is actually a simple convolution.

**Original shifts**

```python focus=13
def gen_shift_tensor(leng, n_shifts):
    """
    Paramters:  
    ----------
    leng: int > 0, number of memory locations
    n_shifts: int > 0, number of allowed shifts (if 1, no shift)

    Returns:
    --------
    shift operation, a tensor with dimensions (n_shifts, leng, leng)
    """
    eye = np.eye(leng)
    shifts = range(n_shifts//2, -n_shifts//2, -1)
    C = np.asarray([np.roll(eye, s, axis=1) for s in shifts])
    return K.variable(C.astype(K.floatx()))
```

The above function first creates an identity matrix and then shifts it multiple times. The input **n_shifts** of this function indicates what kind of shifts we have. When the **shift_n** is $n$, we have a shift range of $\left\{-\frac{n}{2},\dots,-1,0,1,\dots,\frac{n}{2}\right\}$ i.e. for each value in this set there is a corresponding identity matrix that has been shifted according to that value. Each of these shifted matrices when multiplied by another matrix, will shift that matrix with the corresponding shift number.

This function then returns a tensor with **n_shifts** of shifted versions of the identity matrix. Therefore, when this tensor is multiplied by a vector, the results are **n_shifts** shifted versions of that vector.

**Forward shifts**

To exclude negative shifts we change the second argument of `range` from `-n_shifts//2` to `0`. The highlighted line in each listing shows the change.

```python focus=3
def gen_shift_tensor(leng, n_shifts):
    eye = np.eye(leng)
    shifts = range(n_shifts//2, 0 , -1)
    C = np.asarray([np.roll(eye, s, axis=1) for s in shifts])
    return K.variable(C.astype(K.floatx()))
```

The change is made on the third line: we pass $0$ as the second argument to the range function. This will only allow the positive numbers for the shift, which are only the forward shifts.

<div id="try-memory-shifts" data-reading-tool="memory-shift"></div>

## 3. Discussion
We have trained $3$ models for the **Copy Task** (LSTM, Forward-NTM, LSTM-NTM). In this section we aim to address the difficulties we have encountered during this process and provide some analysis of the observed values.

We tried to accomplish our experiment within a reasonable amount of time and with the limited computational resources at hand. Most of the results provided in this report is produced via the use of *[Google Colab](https://colab.research.google.com/)*. A few of the graphs (e.g the write and read head/attention) was produced off-line due to the incompatibility of Google Colab and Tensorflow (eg. *tensorflow.print*) at the time of this report. Using Google Colab let us to have access to a GPU unit which in return cut our computational time to almost $\frac{1}{12}$ of the time that would have been needed without a GPU. It also let us accomplish our task in parallel in a group environment. However, we encountered a few drawbacks. The system would sometimes disconnect us from the GPU and lead to loss of our progress due to memory limitations and/or the process using the GPU for too long. These issues forced us to choose to only train each of our models for a maximum of $200$ epochs. Hence, not being able to fully converge the loss to an optimal value as we originally desired.

Note that according to the paper *[Neural Turing Machines](https://arxiv.org/abs/1410.5401)* to get a sense of convergence for the LSTM-NTM and Feedforward-NTM we had to train our models around $10,000$ and $50,000$ epochs respectively (the paper reported the loss over $1\mathrm{M}$ **epochs**). With our resources this would have taken us $27$ **hours** and $6$ **days** respectively. However as we have mentioned due to interruptions of Google Colab we could not let such trainings to take place.

Now we would like to bring our attention to the plot below:

<details><summary>Show the image display call</summary>

```python
Image("loss_comp_all.jpg")
```

</details>

**Output**

<figure id="figure-5">
<a href="/assets/img/reports/neural-turing-machines/figure-05.webp"><img class="responsive-img" src="/assets/img/reports/neural-turing-machines/figure-05-600.webp" srcset="/assets/img/reports/neural-turing-machines/figure-05-600.webp 600w, /assets/img/reports/neural-turing-machines/figure-05.webp 900w" sizes="(min-width: 48rem) min(600px, calc(100vw - 22rem)), min(600px, calc(100vw - 3rem))" width="900" height="330" alt="Training loss histories for the three copy-task models." loading="lazy" decoding="async"></a>
<figcaption>Individual training histories for the three models. Read each panel on its own scale.</figcaption>
</figure>

Here we can see that each of these models are progressing to decrease the loss. However, the vanilla LSTM is working in much larger scale of loss. If we let the vanilla LSTM to run even further we usually encounter a **reset** in the loss value, i.e. the loss increases and then starts to decreases again (i.e the model forgets what it has learned and it starts to learn again). In the case of LSTM-NTM and Feedforward-NTM we can see that the loss is decreasing and the model is learning however the learning is more significant in the LSTM-NTM. To better compare their progress lets focus on the graph below:

<details><summary>Show the image display call</summary>

```python
Image("loss_com_in_one.png")
```

</details>

**Output**

<figure id="figure-6">
<a href="/assets/img/reports/neural-turing-machines/figure-06.webp"><img class="responsive-img" src="/assets/img/reports/neural-turing-machines/figure-06.webp" width="481" height="330" alt="All three training losses plotted on the same axes." loading="lazy" decoding="async"></a>
<figcaption>The same three models on common axes; the vanilla LSTM sets the scale.</figcaption>
</figure>

Here we can see the significance of NTM methods over the vanilla LSTM. The loss scale is much higher for the vanilla LSTM and it somewhat does not decrease past the first few epochs, as we expected, since it is not suitable for the **Copy Task**. To better see the difference between the Feedforward-NTM and the LSTM-NTM lets focus now on the graph below:

<details><summary>Show the image display call</summary>

```python
Image("loss_comop_in_one2.png")
```

</details>

**Output**

<figure id="figure-7">
<a href="/assets/img/reports/neural-turing-machines/figure-07.webp"><img class="responsive-img" src="/assets/img/reports/neural-turing-machines/figure-07.webp" width="487" height="330" alt="Detail of the loss curves for the two NTM controllers." loading="lazy" decoding="async"></a>
<figcaption>Closer view of the two NTM controllers, without the vanilla LSTM.</figcaption>
</figure>

Here we can see that the drop in loss for LSTM-NTM  is much more significant in comparison to Feedforward-LSTM. This is consistent with the theory mentioned in the paper *[Neural Turing Machines](https://arxiv.org/abs/1410.5401)*. As the training continues we expect that the LSTM-NTM converges faster in comparison to the Feedforward-NTM. One could investigate this claim by letting the models run for about $10,000$ and $50,000$ epochs respectively. A survey on the web revealed in practice, by using good hyper-parameters, the said epochs should be more or less enough for convergence. A few of such surveys could be found in the **References** section of our report.

## References

[1] Graves, A., Wayne, G., Danihelka, I.: ["Neural Turing Machines"](https://arxiv.org/abs/1410.5401). arXiv:1410.5401 (2014).

[2] Graves, A.: ["Generating sequences with recurrent neural networks"](https://arxiv.org/abs/1308.0850). arXiv:1308.0850 (2013).

[3] EderSantana: ["Seya: Neural Turing Machine layer"](https://github.com/EderSantana/seya/blob/master/seya/layers/ntm.py). GitHub.

[4] flomlo: ["ntm_keras"](https://github.com/flomlo/ntm_keras). GitHub.

[5] SigmaQuan: ["NTM-Keras"](https://github.com/SigmaQuan/NTM-Keras). GitHub.

[6] carpedm20: ["NTM-tensorflow"](https://github.com/carpedm20/NTM-tensorflow). GitHub.

[7] shawntan: ["neural-turing-machines"](https://github.com/shawntan/neural-turing-machines). GitHub.

[8] snipsco: ["ntm-lasagne"](https://github.com/snipsco/ntm-lasagne). GitHub.
