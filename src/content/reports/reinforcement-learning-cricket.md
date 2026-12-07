---
title: "Reinforcement Learning for Sports: Cricket"
description: "Two agents learn to set and chase a cricket target using tabular, actor-critic and kernel-based reinforcement learning."
---

## Abstract

Reinforcement learning has already made its mark of expertise in two player strategy games
such as chess and GO that require sequential decision making. The game of cricket is also a
game between two high level entities (teams) and involves sequential decision making under
uncertainty. It requires customizing one’s strategy according to the situation they are facing.
At the heart of it, we can view it with similar reinforcement learning problem formulation
where the teams can be modeled as agents. The difference however, is in the knowledge that
the two agents carry at a point in the game supporting their actions is not exactly the same
giving rise to the need for formulating two separate environments for one game and training
two separate agents unlike regular minimax or zero-sum game.

<!-- contents -->

## 1 Introduction

In this project we have used reinforcement learning to model the sequential decision making that
goes into the game of cricket.

### 1.1 Overview of the game of cricket

**How is the target set?** Team 1 bats first. The points it scores across a fixed number of opportunities set the target that Team 2 chases. Team 2 wins if it reaches the target; otherwise Team 1 wins. Each successful shot earns 1, 2, 4 or 6 points. Shots worth more points are less likely to succeed.

**How does a turn end?** A failed shot eliminates the batter. A team's turn ends when it runs out of hits or all its members have been eliminated. Team 2 can also finish early by reaching its target.

**Why change the risk of a shot?** Team 1 wants a high score but needs batters to survive long enough to make it. On the final hit there is no later opportunity to protect, so aiming for six points can make sense. Team 2 faces a different tradeoff: if it needs just one point and has only one batter left, the safest one-point shot can win the game. The value of an action depends on the state, which motivates the reinforcement learning formulation.

## 2 Methodology

**Team 1: set a target.** Compare [Q(λ)](#221-q-learning), [double Q-learning](#222-double-q-learning) and [weighted double Q-learning](#223-double-weighted-q-learningdwq-learning) for the batting side that sets the score. In the update equations, $Q_1$ and $Q_2$ are two value estimators for the same agent, not the two teams.

**Team 2: chase a target.** Compare an [actor-critic policy](#231-policy-gradient-method) with [kernel-based value estimates](#232-kernel-based-reinforcement-learning) for the side that knows how many points it still needs.

### 2.1 Environments

The game is played between two teams namely, Team 1 and Team 2, and both these entities have
a slightly different information through their batting turns. The Team 1 has information about
how many hits it has already utilized and how many members of it’s team are eliminated whereas
Team 2 along with these two pieces of knowledge also has a third piece of information which tells
it how much more points it needs to obtain to achieve the target and win the game. Also, the
goal of both these entities is different Team 1 has a goal as mentioned earlier to set targets as
high as possible and make it harder for Team 2 to achieve them. On the other hand Team 2 has a
fixed target in front of it to achieve throughout it’s batting turn and it’s sole purpose is to achieve
that. Owing to the fact that both teams have different bits of information and goal guiding their
decision making through their batting turn, if modeled as RL agents these would need two different
environments.

[Figure 1](#figure-1) shows the outline of both the environments. The action space remains
the same for both the environments. Here, to keep the matter simplified we have kept the action
numbers or labels to be the same number as the maximum number of points associated with the
action. The probability of an action being successful is also mentioned and are in a decreasing
trend with the increase in the points they offer on success. Coming to the reward function for Team
1’s environment a reward upon an action is the number of points earned and hence the return at
the end of an episode in this case a batting turn is the score set by the team. On the other hand
for Team 2 all the non-terminal states have a reward of zero. The terminal states give a reward of
+1 if the target is achieved otherwise the reward associated with the terminal states is −1.

<figure id="figure-1">
<a href="/assets/img/reports/reinforcement-learning-cricket/environments.webp"><img class="responsive-img" src="/assets/img/reports/reinforcement-learning-cricket/environments-600.webp" srcset="/assets/img/reports/reinforcement-learning-cricket/environments-600.webp 600w, /assets/img/reports/reinforcement-learning-cricket/environments.webp 677w" sizes="(min-width: 48rem) min(600px, calc(100vw - 22rem)), min(600px, calc(100vw - 3rem))" width="677" height="221" alt="Actions 1, 2, 4 and 6 succeed with probabilities 0.95, 0.88, 0.8 and 0.6. Both teams track hits and eliminations; Team 2 also tracks points to target." loading="lazy" decoding="async"></a>
<figcaption>Figure 1: Outline of the Environments for Team 1 (Agent 1) and Team 2 (Agent 2).</figcaption>
</figure>

**Shared shots in the simulated environment**

| Shot value (points) | Probability of success |
| ---: | ---: |
| **1** | 0.95 |
| **2** | 0.88 |
| **4** | 0.8 |
| **6** | 0.6 |

<div id="last-hit" data-reading-tool="cricket-shot"></div>

<div class="report-table stack-table">

**What each agent knows and earns**

| Agent | Observations | Reward | Objective |
| --- | --- | --- | --- |
| **Team 1** | Hits used and members eliminated | Points earned on each hit | Set a high target |
| **Team 2** | Hits used, members eliminated and points still needed | Zero before termination; +1 on reaching the target, −1 otherwise | Reach the target |

</div>

The important point to note here is that the environments that have been implemented can be
used to initialize instances of environments with different values of state features so that one can
test their methods. For the purpose of this project we have used the instance of the game with 6
hits per batting turn and 2 members per team to train our agents to play.

### 2.2 Learning for team (agent) 1

As seen in [section [2.1]](#21-environments) the state space for agent 1’s environment is defined by two variables
indicating the number of hits utilized and the number of members eliminated prior to the current
situation. In our case dealing with a game having 6 hits per turn and 2 members per team as
mentioned earlier makes the state space for agent 1 to be tractable enough for the use of tabular
methods for learning. We used the methods:

- Q(λ)-learning
- n-step double Q-learning
- n-step double weighted Q-learning ([Zhang et al., 2017](https://doi.org/10.24963/ijcai.2017/483))

#### 2.2.1 Q(λ)-learning

Q(λ)-learning is a variant of Q-learning with eligibility traces for better handling of credit assignment
and bridging the gap between one -step and Monte-Carlo backup to settle for a better bias
variance trade-off. We use the Watkin’s Q(λ) ([Watkins, 1989](https://doi.org/10.17863/CAM.132164)) version here. After every step of the episode
the update rule for Q(λ) as shown in [equation [1]](#equation-1) below is used to update the Q value for every
state action pair(s,a):

<div id="equation-1">

$$
Q_{t+1}(s,a) = Q_t(s,a) + \alpha\delta_t e_t(s,a) \tag{1}
$$

</div>

Where:

- $\alpha \in [0,1]$ is the learning rate
- $\delta_t = r_{t+1} + \gamma\max_{a'}(Q_t(s_{t+1},a')) - Q(s_t,a_t)$ with $r_{t+1}$ being the reward at time $t+1$
- $\gamma \in [0,1]$ is the discount factor
- $\lambda$ is the trace decay parameter and can range from 0 to 1
- $e_t(s,a)$ is the eligibility trace vector updated in the following manner:

  - $e_t(s,a) = 1+\gamma\lambda e_{t-1}(s,a)$ if $s=s_t$, $a=a_t$, and $Q_{t-1}(s_t,a_t)=\max_a Q_{t-1}(s_t,a)$.
  - $e_t(s,a) = 0$ if $Q_{t-1}(s_t,a_t)\ne\max_a Q_{t-1}(s_t,a)$.
  - $e_t(s,a) = \gamma\lambda e_{t-1}(s,a)$ otherwise.

As seen from the above [equation [1]](#equation-1) for Watkin’s Q(λ) the eligibility trace is set to zero at the first
non-greedy action. This is done so that there are no backups for a non-greedy actions.

#### 2.2.2 Double Q-learning

The Q-learning method uses a single estimator to estimate the maximum expected value of
$Q(s',a')$ i.e. $\max_{a'}\mathbf{E}\{Q(s',a')\}$. It estimates this by calculating $\max_{a'} Q(s',a')$ which is a sample
drawn from a probability distribution with expectation of $\mathbf{E}\{\max_{a'} Q(s',a')\}$ ([Zhang et al., 2017](https://doi.org/10.24963/ijcai.2017/483)). As
$\mathbf{E}\{\max_{a'} Q(s',a')\} \ge \max_{a'}\mathbf{E}\{Q(s',a')\}$ the Q-learning estimate suffers from a maximization
bias or a positive bias as explained in [Sutton and Barto, 1998](https://mitpress.mit.edu/9780262193986/reinforcement-learning/).

In our setting the reward function is stochastic
and Q-learning can suffer from maximization bias and overestimate Q values of state action pairs
resulting in the choice of suboptimal actions. Hence, we thought it is worth trying the double
Q-learning approach. Double Q-learning algorithm as mentioned in [Sutton and Barto, 1998](https://mitpress.mit.edu/9780262193986/reinforcement-learning/) unlike Q-learning does
not use the same set of samples to find the maximizing action and to estimate it’s value. It keeps
two Q functions namely $Q_1$ and $Q_2$ and learns them using two separate sets of samples.

Here we
use the n-step version of double Q-learning. In the n-step version the Q value update of a state
action pair is based on the target calculated by summing the next n discounted rewards and the
accordingly discounted estimated Q value of the state and the maximizing action n steps later.
After every step in an episode one of the two Q functions is randomly selected to be updated by
this method and the estimate of the state and maximizing action n-steps later is given by the other
Q function. The maximizing action n-steps later is determined based on Q function whose value
is to be updated. For example if $Q_1$ is to be updated for state action pair that occurred at time $t$
($s_t = s, a_t = a$) then the update rule given below in the set of [equations [2]](#equation-2) needs to be used:

<div id="equation-2" class="equation-system">

$$
G_{t:t+n} = \sum_{i=t+1}^{\min(t+n,T)} \gamma^{i-t-1}r_i
$$

$$
G_{t:t+n} = G_{t:t+n}+\gamma^n Q_2(s_{t+n},\allowbreak \arg\max_a Q_1(s_{t+n},a)) \quad \allowbreak \text{if } (t+n)<T
$$

$$
\delta = G_{t:t+n}-Q_1(s_t,a_t)
$$

$$
Q_1(s_t,a_t) = Q_1(s_t,a_t)+\alpha\delta \tag{2}
$$

</div>

Where,

- $T$ is the time-step when the episode terminates
- $\gamma$ is the discount factor
- $r_i$ is the reward encountered at time step i
- The other symbols have the same meaning as they had for [equation [1]](#equation-1)

#### 2.2.3 Double weighted Q-learning(DWQ learning)

DWQ learning introduced recently in [Zhang et al., 2017](https://doi.org/10.24963/ijcai.2017/483) is an intermix of Q-learning and double Q-learning.
Double Q-learning deals with the overestimation arising due to the maximization bias in case of Q-learning
but suffers from negative bias as shown in [Zhang et al., 2017](https://doi.org/10.24963/ijcai.2017/483). Double Q learning as shown in [section
[2.2.2]](#222-double-q-learning) finds the maximizing action $a^*$ using the Q function that is to be updated, without loss of
generality let us say we update $Q_1$ and the state whose maximum expected value is to be estimated
as $s'$. Therefore, $a^* = \arg\max_a(Q_1(s',a))$. However, to update $Q_1$ the estimate of the Q value of
the pair $(s',a^*)$ $Q_2(s',a^*)$ is used which is estimated using different set of samples than those used
to estimate $Q_1$. Hence, $Q_2(s',a^*)$ is a sample from the probability distribution with expectation
$\mathbf{E}[Q_2(s',a^*)]=\mathbf{E}[Q(s',a^*)]$ and $\mathbf{E}[Q_2(s',a^*)]\le\max_a\mathbf{E}[(Q(s',a))]$ which leads to the estimations
suffering from negative biases.

To deal with the overestimation of Q-learning and underestimation
of double Q-learning DWQ learning comes to the rescue. For DWQ learning, we also have adapted
the n-step version as we did in the case of double Q-learning. DWQ learning like double Q-learning
stores two separate Q functions $Q_1$ and $Q_2$. At a given time step randomly chooses to update any
one of them with equal probability. Similar to the other two approaches the target towards which
the Q function selected to be updated is determined as a sum of the discounted rewards occurring
in the next n-steps and an estimation of the value of the state occurring after n-steps discounted
appropriately.

What differs is how the value of the state which is n-steps away and whose maximum
expected value is to be estimated is derived. Let us say without loss of generality if we want to
update the $Q_1$ function then the state update is as follows:

<div id="equation-3" class="equation-system">

$$
a^* = \arg\max_a Q_1(s,a)
$$

$$
a^L = \arg\min_a Q_1(s,a)
$$

$$
\beta^1 = \frac{|Q_2(s,a^*)-Q_2(s,a^L)|}{c+|Q_2(s,a^*)-Q_2(s,a^L)|} \quad \allowbreak \text{where } c\ge 0
$$

$$
G_{t:t+n} = \sum_{i=t+1}^{\min(t+n,T)}\gamma^{i-t-1}r_i
$$

$$
G_{t:t+n} = G_{t:t+n}+\gamma^n\bigl[\beta^1 Q_1(s,a^*)+(1-\beta^1)Q_2(s,a^*)\bigr] \quad \allowbreak \text{if }(t+n)<T
$$

$$
\delta = G_{t:t+n}-Q_1(s_t,a_t)
$$

$$
Q_1(s_t,a_t) = Q_1(s_t,a_t)+\alpha\delta \tag{3}
$$

</div>

Where, the symbols have the same meanings as in equations [[1]](#equation-1) and [[2]](#equation-2). We can see that the
update target that DWQ learning estimates involves a weighted average of the two Q functions
and this helps to eliminate the problem of overestimation and underestimation caused in the cases
of Q-learning and double Q-learning. The weighting is controlled by the parameter $c$. On the two
extremes for $c=0$ and $c=\infty$ lie the Q-learning and double Q-learning updates. And on changing
the parameter $c$ one can settle for an intermix of Q-learning and double Q-learning.

### 2.3 Learning for team (agent) 2

In [section [2.1]](#21-environments), we have mentioned that the state space for Agent 2 is one dimension larger than
that of Agent 1. This extra dimension corresponds to how far the current score is from the target.
This results in a much larger number of possible states and makes it difficult to solve the problem
using tabular methods. Under our setting, with the agent having 2 members per team and 6 hits,
there are more than 350 states in the state space of this agent as in our setting the feature "points
to target" can range from 0 to 36(reward of 6 on every hit) both inclusive. It is important to note
that the number of states in the state space of this agent will exponentially increase if it is given
more members and more hits. This motivated us to explore non-tabular methods for the learning
of this agent. We have considered the following two methods:

- Policy Gradient Method
- Kernel-Based Reinforcement Learning Method

#### 2.3.1 Policy gradient method

A policy gradient method allows for the need of fewer parameters when learning in a large or
continuous state space. To learn an optimal behavior for the second agent, we employed an actor-critic
method which combines the idea of policy gradient and value function approximation ([Sutton and Barto, 1998](https://mitpress.mit.edu/9780262193986/reinforcement-learning/)).
The idea here is that at every step the actor (policy) can evaluate if the action it took was good or
bad according to the critic. Then the parameters will be adjusted to perform that action more or
less often depending on whether the action was good or bad respectively. The actor-critic method
used here takes advantage of eligibility traces on both actor and critic to assign credit to the most
recent and most frequent features. The motivation behind the use of the eligibility traces for this
method was to adjust the actor (policy) in the direction that all the critics think is better.
The actor is defined as:

$$
\pi(a \mid s,\theta)=\mathit{softmax}(h(s,a,\theta))
$$

Where $h$ is the parameterized numerical preferences for each state-action pair. We define $h$ to be:

$$
\theta^T x(s,a)
$$

This means that we define our preferences to be linear in features. Where the feature vector $x$ is
simply given by:

$$
\begin{gathered}
[1,s,1,0,0,0]\\
[1,s,0,1,0,0]\\
[1,s,0,0,1,0]\\
[1,s,0,0,0,1]
\end{gathered}
$$

For action 1, 2, 3, 4 respectively. The vector $s$ here indicates the state of the agent. Note that
under this definition we have:

$$
\nabla_\theta \ln\pi(a\mid s,\theta)=x(s,a)-\sum_b\pi(b\mid s,\theta)x(s,b)
$$

The critic function $\hat{v}(s,w)$ is given by $w^T x(s)$ where $x(s)$ is the degree 1 polynomial feature of
state $s$, therefore we have:

$$
x(s)=[1,s]
$$

Note that in this definition we have:

$$
\nabla_w\hat{v}(s,a)=x(s)
$$

The algorithm we used can be formulated as below:

```pseudocode
For each episode:
    Initialize S (the first state of the episode)
    z^θ ← 0 (eligibility trace vector)
    z^w ← 0 (eligibility trace vector)
    I ← 1
    Loop until S is the terminal state:
        A ∼ π(S, θ)
        Take action A, observe S′, R
        δ ← R + γv̂(S′, w) − v̂(S, w)
        z^w ← γλ^w z^w + I∇_w v̂(S, w)
        z^θ ← γλ^θ z^θ + I∇_θ lnπ(A|S, θ)
        w ← w + α^w δz^w
        θ ← θ + α^θ δz^θ
        I ← γI
        S ← S′
```

where,

- $\gamma$ is the discount factor
- $\lambda$ is the trace decay parameter ranging in $[0,1]$

#### 2.3.2 Kernel-based reinforcement learning

In this section we propose the use of kernel-based reinforcement learning ([Ormoneit and Sen, 2002](https://doi.org/10.1023/A:1017928328829)) to model the act
of chasing targets for Agent 2.

Kernel-based reinforcement learning is a non-parametric method that assigns value function
estimates to states along a trajectory and iteratively updates these estimates until convergence
is reached. This estimated value function can then be used to infer the value of unseen states,
assuming that the user can define a similarity metric, or a kernel, that effectively maps new
observations to this approximated value function. In doing so, an agent can act successfully in an
environment by only relying on the data acquired from this sample trajectory.

As mentioned, the user must define a metric by which similarity will be measured across states.
For our experiments, we used the additive chi-square kernel ([Pedregosa et al., 2011](https://www.jmlr.org/papers/v12/pedregosa11a.html)) which gives a measure of
similarity between two vectors $x$ and $y$ as:

<div id="equation-4">

$$
k(x,y)=-\sum_i\frac{(x[i]-y[i])^2}{x[i]+y[i]} \tag{4}
$$

</div>

We begin collecting data by initializing the environment with a random target between 0 and
36 and allow the agent to perform randomly until a set of $m$ transitions and immediate rewards
have been collected for each action $\in \{0,1,2,3\}$.

Once collected, we build two matrices with these transitions and rewards. The first, $\Theta$, is of
dimension $m \times 4 \times m$ and is composed of stacked matrices of size $m \times m$ each representing the
similarity between each starting point and each end point across all sampled transitions. This
similarity is computed by using a user-defined kernel. In our case, we used the ‘additive chi-square
kernel’ to define this similarity across states. The second matrix $\hat R$ is simply a $m \times 4$ matrix
representing rewards for each transition, per action.

Next, a user defines a discount factor and initializes, ‘current’ $\hat J$ and ‘subsequent’ $\hat J'$ value
functions to zero matrices of size $m \times 4$ and performs value iteration using the following update
rule until convergence is reached.

<div id="equation-5">

$$
\hat J' := \max_{axis=2}\left(\Theta\left[\hat R + \gamma\hat J\right]\right) \tag{5}
$$

</div>

Where $\max_{axis=2}$, represents an operator that takes a $m \times 4 \times 4$ matrix maximizes over the second
axis and returns a $m \times 4$ matrix, that is the new value function $\hat J$ representing a value for each of
the four actions across all of the sampled states.

At this point, our value function has been approximated and the action-value of a new unseen
sample $x$ can be inferred using the following function:

<div id="equation-6">

$$
J_a(x)=\sum_{(s,s',r)\in S^a} k(x,s)\left[r+\gamma J(s')\right] \tag{6}
$$

</div>

Where $(s,s')$ and $r$ are transition-reward pairs from the set of observed samples and $k$ is the same
kernel function used to generate $\Theta$. This outputs a single value representing the value of taking
action $a$ in state $x$. We then return a list of four values corresponding to each of the actions and
the agent selects the action corresponding to the maximum value of this list.

## 3 Results

### 3.1 Results for agent 1

As mentioned earlier in [section [2.2]](#22-learning-for-team-agent-1) we used Q(λ), n-step double Q-learning and n-step double
weighted Q-learning methods for agent 1. The hyper-parameters for the methods were chosen by
comparing the root mean square error(RMSE) between the state values $V(s)$ estimated by the
methods and the true $V_*(s)$ obtained by solving the Bellman equation. [Table [1]](#table-1) shows the set
of hyper-parameters for each of the methods that gave the lowest RMSE values. To settle down
on the hyper-parameter values the performance measured on the RMSE metric was averaged over
10 runs. The comparison using the RMSE values amongst different set of hyper-parameters for
the methods Q(λ) and n-step double Q-learning is shown in [Figure 2](#figure-2). Note that such a plot for
the n-step double weighted Q-learning method is not presented here as the plot has a very large
number of curves as there are more hyper-parameters to fit making it complicated to follow for the
viewer.

<div id="table-1" class="report-table">

**Table 1: Tabular methods used for agent 1 along with their best performing parameters according to the RMSE metric**

| Sr. No | Method | Hyper-parameters |
| ---: | --- | --- |
| 1. | **Q(λ)** | $\alpha=0.2,\ \lambda=0.8$ |
| 2. | **n-step double Q** | $\alpha=0.2,\ n=4$ |
| 3. | **n-step double weighted Q** | $\alpha=0.2,\ n=3,\ c=1$ |

</div>

**Agent 1 tuning metric:** root mean square error against the Bellman state values, averaged over ten runs.

<figure id="figure-2">
<a href="/assets/img/reports/reinforcement-learning-cricket/hyperparameters.webp"><img class="responsive-img" src="/assets/img/reports/reinforcement-learning-cricket/hyperparameters-600.webp" srcset="/assets/img/reports/reinforcement-learning-cricket/hyperparameters-600.webp 600w, /assets/img/reports/reinforcement-learning-cricket/hyperparameters.webp 1187w" sizes="(min-width: 48rem) min(600px, calc(100vw - 22rem)), min(600px, calc(100vw - 3rem))" width="1187" height="411" alt="RMSE versus learning rate, with curves for different trace decays on the left and step counts on the right." loading="lazy" decoding="async"></a>
<figcaption>Figure 2: Comparison of performance between different hyper-parameter sets for Q(|lambda) and n-step double Q-learning.</figcaption>
</figure>

The performance for the best hyper-parameter sets of the three methods can be seen in [Figure
[3]](#figure-3). The metric used here is the average score per episode or also simply called as the running
average averaged over 10 runs. The bottommost orange dashed line shows the mean score that
agent achieves upon playing according to a equiprobable random policy. The topmost blue dashed
line gives the mean score that the agent achieves when playing according to the optimal policy
derived by solving the Bellman equation. The 3 curves in between these two dashed lines correspond
to our methods. We see that n-step double weighted Q performs the best amongst all the three
and Q(λ) performs the worst.

**Agent 1 performance metric:** running average score per episode, compared with the random and optimal policies.

<figure id="figure-3">
<a href="/assets/img/reports/reinforcement-learning-cricket/tabular-performance.webp"><img class="responsive-img" src="/assets/img/reports/reinforcement-learning-cricket/tabular-performance-600.webp" srcset="/assets/img/reports/reinforcement-learning-cricket/tabular-performance-600.webp 600w, /assets/img/reports/reinforcement-learning-cricket/tabular-performance.webp 1301w" sizes="(min-width: 48rem) min(600px, calc(100vw - 22rem)), min(600px, calc(100vw - 3rem))" width="1301" height="674" alt="Running average scores for three learning methods between the random and optimal policy baselines." loading="lazy" decoding="async"></a>
<figcaption>Figure 3: Comparison of performance between Q(λ), n-step double Q-learning, n-step double weighted Q-learning (DWQ), random policy and optimal policy.</figcaption>
</figure>

### 3.2 Results for agent 2

#### 3.2.1 Policy gradient method

The performance of this approach in learning for agent 2 can be investigated in [Figure [4]](#figure-4). As
seen from the figure, the agent learns to win about 46.25% of the time which in comparison to the
random policy with 12.5% of the time winning is about 3 times more improvement. The agent here
is almost winning and losing half the time. This indicates that the agent is almost at an equilibrium
with respect to the first agent and given the randomness of the environment that is an ideal state
to be at.

**Agent 2 performance metric:** Figure 4 plots average return, not percent wins. The corresponding win rates reported in the text are 46.25% and 12.5%.

<figure id="figure-4">
<a href="/assets/img/reports/reinforcement-learning-cricket/actor-critic.webp"><img class="responsive-img" src="/assets/img/reports/reinforcement-learning-cricket/actor-critic.webp" width="528" height="359" alt="Average return rises with training for the actor-critic policy while the random policy baseline stays flat." loading="lazy" decoding="async"></a>
<figcaption>Figure 4: Average performance of Actor-Critic method in comparison to the random policy.</figcaption>
</figure>

Note that the Actor-Critic method we used to train the agent has 5 hyper parameters. The
set of hyper-parameters used to produce the results for this method, was chosen by an exhaustive
grid search mechanism. The set of hyper-parameters which resulted in a highest average (over 10
runs) score (after 1000 episodes) was chosen to proceed the learning with. The chosen values for
the hyper-parameters are listed in the [table [2]](#table-2):

<div id="table-2" class="report-table">

**Table 2: Policy gradient hyper-parameters which performed best in the learning of the agent 2**

| $\gamma$ | $\lambda^\theta$ | $\lambda^w$ | $\alpha^\theta$ | $\alpha^w$ |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.5 | 0.5 | 0.0001 | 0.001 |

</div>

#### 3.2.2 Kernel-based reinforcement learning

In this section, performance is measured as the percentage of wins over 1000 games. First, we
defined a set of kernels that were to be tested with our algorithm. Of the kernel functions tested,
three resulted in behavior that performed better than the random: radial basis function, chi-square
and additive chi-square kernels, yielding percent wins of 0.41, 0.46 and 0.68, respectively.
Performance was highest using the additive chi-square ([Figure 5](#figure-5)) and thus we opted to use this
kernel for the remainder of our experiments.

**Kernel choice:** compare wins over 1,000 games for each of the three kernels.

<figure id="figure-5">
<a href="/assets/img/reports/reinforcement-learning-cricket/kernel-comparison.webp"><img class="responsive-img" src="/assets/img/reports/reinforcement-learning-cricket/kernel-comparison-600.webp" srcset="/assets/img/reports/reinforcement-learning-cricket/kernel-comparison-600.webp 600w, /assets/img/reports/reinforcement-learning-cricket/kernel-comparison-1200.webp 1200w, /assets/img/reports/reinforcement-learning-cricket/kernel-comparison.webp 1800w" sizes="(min-width: 48rem) min(600px, calc(100vw - 22rem)), min(600px, calc(100vw - 3rem))" width="1800" height="1201" alt="Win rates across the RBF, chi-square and additive chi-square kernels; the last kernel performs best." loading="lazy" decoding="async"></a>
<figcaption>Figure 5: Percent win over 1000 games for three different kernels: radial basis function (rbf), chi-square and additive chi-square.</figcaption>
</figure>

Next, we randomly explore the environment and collect data to iteratively approximate the value
function. For each of the four actions in the agent’s action space, we randomly sampled $m$ transitions
in an environment with a target that is randomly re-initialized, upon termination of episode,
to a value between zero and 36. This repeats until all action-transition-lists are of length $m$. We
randomize the target with which we initialize the environment to diversify the state-transitions
that we obtain at the sampling step.

The effect of varying the number of sampled transitions $m$
is depicted in [Figure 6](#figure-6) . Increasing the number of transitions sampled beyond 100 does not seem
to improve maximal performance of the agent. In light of this observation, we chose to continue
the remainder of our analysis using $m=100$ for computational efficiency. Although 100 data
points seems to be sufficient for learning in most experiments, it appears that in some cases the
data gathering does not acquire enough relevant information to converge to a value function and
ultimately a policy that will lead the agent to choose winning actions. Although increasing the sample
size does not increase the maximal performance, it may remedy the above-mentioned issue by
guaranteeing that the approximate value function is based on a larger, more diverse set of samples.

**Sample count:** vary transitions per action. The chosen value for later experiments was 100.

<figure id="figure-6">
<a href="/assets/img/reports/reinforcement-learning-cricket/sampled-transitions.webp"><img class="responsive-img" src="/assets/img/reports/reinforcement-learning-cricket/sampled-transitions.webp" width="495" height="344" alt="Kernel-based and random policy win rates plotted against the number of transitions sampled per action." loading="lazy" decoding="async"></a>
<figcaption>Figure 6: The effect of increasing the number of sampled transitions at the data acquisition step.</figcaption>
</figure>

To perform value iteration on the matrices built from sampled transitions, we must define a discount
factor $\gamma$. We tested a range of $\gamma$ within 0.1 and 1.0 and did not observe a significant effect
of $\gamma$ on performance ([Figure 7](#figure-7)). We therefore arbitrarily selected our value of $\gamma$ to be 0.95 for all
other experiments.

**Discount factor:** vary γ while measuring wins over 1,000 games.

<figure id="figure-7">
<a href="/assets/img/reports/reinforcement-learning-cricket/discount-factors.webp"><img class="responsive-img" src="/assets/img/reports/reinforcement-learning-cricket/discount-factors.webp" width="495" height="344" alt="Win rate versus discount factor for the kernel-based agent and the random baseline." loading="lazy" decoding="async"></a>
<figcaption>Figure 7: The effect of various discount factors on the performance of the agent over 1000 games.</figcaption>
</figure>

Finally we tested the effect of increasing the target score of the agent. We tested targets scores
ranging from 0 to 50, of which two target scores, 40 and 50, are unattainable by the agent. That
is, given the starting conditions of the environment (a maximum of 6 hits), the maximal score
that an agent can attain is 36. [Figure 8](#figure-8) depicts the performance of the agent over these target
scores. As expected, both the KBRL and random agents perform quite well for target scores near
zero. As we increase the target score toward unattainable goals, the performance of the random
agent quickly tapers off while that of the KBRL agent does so at a slower rate. For targets 40
and 50, both agents achieve a percent win of zero as the score is unachievable. It is also worth
noting that the average performance over all valid targets (target $\le 36$) is slightly higher than
the performance of our policy gradient method, although it is based on 6 data points and so this
increase in performance may not be significant.

**Target score:** vary the points required to win. With six hits, 36 is the maximum possible score; targets of 40 and 50 are unreachable.

<figure id="figure-8">
<a href="/assets/img/reports/reinforcement-learning-cricket/target-scores.webp"><img class="responsive-img" src="/assets/img/reports/reinforcement-learning-cricket/target-scores.webp" width="495" height="344" alt="Win rate falls as the target increases; neither agent wins at the unattainable scores of 40 and 50." loading="lazy" decoding="async"></a>
<figcaption>Figure 8: The effect of increasing the target score on performance of the agent over 1000 games.</figcaption>
</figure>

## 4 Discussion

For a related use of sampled transitions in different environments, [follow the kernel construction for CartPole and Acrobot](/projects/kernel-based-reinforcement-learning#1-function-development). Those tests use a Gaussian kernel rather than the cricket experiment's selected additive chi-square kernel.

In case of agent 1, as seen from the results in [section [3.1]](#31-results-for-agent-1) uphold the claims made about double
Q-learning improving upon Q-learning, and double weighted Q-learning improving on both double
Q-learning and Q-learning in [section [2.2]](#22-learning-for-team-agent-1) is upheld in case of our task. This is credited to the
fact that the reward function in our task is non-deterministic in nature causing the errors due
to negative and positive biases. Also, due the non-deterministic nature of the reward function
the learning requires a considerably large number of episodes while other tasks with deterministic
reward functions like the grid-world with the same amount of state action pairs require about
only a tenth of the amount of episodes to learn. This may be a problem if the size of the state
space increases and may have to be dealt with techniques such as integrated planning and learning
tabular methods or non-tabular approximation methods.

In the case of the agent 2, as mentioned in [section [3.2.1]](#321-policy-gradient-method) we observe that both the policy gradient
and kernel-based reinforcement learning approaches perform well in our environment. However,
the need for future improvements is apparent. For policy-gradient method, we can explore more
complex architectures, such as neural networks for our actor and critic functions.

In [section [2.3.1]](#231-policy-gradient-method) we made a few architectural choices to implement the method, such as linear
function approximation and linear features. The function approximation, could possibly benefit
from deep learning models. The features used in the method could as well be changed to other
feature mappings in hopes of better performance. However since the result we found using linear
function approximation and linear features was satisfying we did not explore other models.

The kernel-based reinforcement learning method, can be improved in two different ways. Firstly,
we can increase the number of transition acquired at the data acquisition step which would result in
a larger and more diverse set of transition samples. However, doing so greatly increase computation
time and thus a second improvement can be to use implement parallelized computations of kernel
functions to speed up the generation of the matrices required for value iteration.

*In collaboration with Julyan Keller-Baruch and Navin Mordani.*

## References

<span id="ref-os02"></span>[1] Ormoneit, D., Sen, Ś.: ["Kernel-based reinforcement learning"](https://doi.org/10.1023/A:1017928328829). Machine Learning 49(2):161–178 (2002).

<span id="ref-pvg11"></span>[2] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., Duchesnay, E.: ["Scikit-learn: Machine learning in Python"](https://www.jmlr.org/papers/v12/pedregosa11a.html). Journal of Machine Learning Research 12:2825–2830 (2011).

<span id="ref-sb98"></span>[3] Sutton, R.S., Barto, A.G.: ["Reinforcement learning: An introduction"](https://mitpress.mit.edu/9780262193986/reinforcement-learning/). MIT Press (1998).

<span id="ref-wat89"></span>[4] Watkins, C.J.C.H.: ["Learning from delayed rewards"](https://doi.org/10.17863/CAM.132164). PhD thesis, University of Cambridge, Cambridge, England (1989).

<span id="ref-zpk17"></span>[5] Zhang, Z., Pan, Z., Kochenderfer, M.J.: ["Weighted double Q-learning"](https://doi.org/10.24963/ijcai.2017/483). Proceedings of the Twenty-Sixth International Joint Conference on Artificial Intelligence (2017).
