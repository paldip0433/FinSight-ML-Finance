"""Original FinSight research implementations.

Requires notebook-specific dependencies.
Not an independently executable public API.
"""


# Original notebook cell 643
# Dependencies: RL_ASSETS, gym, np, pd, spaces
class PPOPortfolioEnv(gym.Env):

    """
    Corrected long-only fully-invested PPO portfolio environment.

    STATE
    -----
    Observation consists of:

        1. Standardized historical returns:
           lookback x n_assets

        2. Current pre-trade portfolio weights:
           n_assets

    Therefore:

        observation dimension
        = lookback*n_assets + n_assets

    For 8 assets and 60-day lookback:

        60*8 + 8 = 488


    ACTION
    ------
    PPO produces actions in [-1, 1].

    These are mapped to logits:

        logits = 5 * action

    Softmax converts logits into:

        target portfolio weights

    The resulting portfolio is:

        long-only
        fully invested
        weights sum to 1


    REWARD
    ------
    Reward is:

        log(net wealth growth)

    where:

        net growth
        =
        (1 + gross return)
        *
        (1 - transaction cost)


    PORTFOLIO DYNAMICS
    ------------------
    Turnover is calculated against the actual
    pre-trade portfolio weights.

    After the asset returns occur, portfolio
    weights drift naturally.

    Those drifted weights become the next
    period's pre-trade weights.

    RAW RETURNS are used for actual portfolio
    performance.

    STANDARDIZED RETURNS are used ONLY for
    observations.
    """

    metadata = {
        "render_modes": []
    }


    def __init__(
        self,
        returns,
        observation_returns=None,
        lookback=60,
        transaction_cost=0.001,
        dates=None,
        initial_weights=None
    ):

        super().__init__()


        # ====================================================
        # RAW RETURNS
        # ====================================================

        self.returns = np.asarray(
            returns,
            dtype=np.float64
        )

        if self.returns.ndim != 2:

            raise ValueError(
                "returns must be a 2-dimensional array."
            )


        self.n_assets = (
            self.returns.shape[1]
        )


        # ====================================================
        # OBSERVATION RETURNS
        # ====================================================

        if observation_returns is None:

            self.observation_returns = (
                self.returns.copy()
            )

        else:

            self.observation_returns = np.asarray(
                observation_returns,
                dtype=np.float64
            )


        if (
            self.observation_returns.shape
            != self.returns.shape
        ):

            raise ValueError(
                "observation_returns must have "
                "the same shape as returns."
            )


        # ====================================================
        # BASIC CONFIGURATION
        # ====================================================

        self.lookback = int(
            lookback
        )

        self.transaction_cost = float(
            transaction_cost
        )


        if self.lookback <= 0:

            raise ValueError(
                "lookback must be positive."
            )


        if len(self.returns) <= self.lookback:

            raise ValueError(
                "Not enough observations for "
                "the specified lookback."
            )


        # ====================================================
        # DATES
        # ====================================================

        if dates is not None:

            self.dates = pd.DatetimeIndex(
                dates
            )

            if len(self.dates) != len(
                self.returns
            ):

                raise ValueError(
                    "dates and returns must have "
                    "the same length."
                )

        else:

            self.dates = None


        # ====================================================
        # INITIAL WEIGHTS
        # ====================================================

        if initial_weights is None:

            self.initial_weights = (
                np.ones(self.n_assets)
                / self.n_assets
            )

        else:

            initial_weights = np.asarray(
                initial_weights,
                dtype=np.float64
            )

            initial_weights = np.maximum(
                initial_weights,
                0.0
            )

            if initial_weights.sum() <= 0:

                raise ValueError(
                    "Initial weights must have "
                    "positive sum."
                )

            self.initial_weights = (
                initial_weights
                / initial_weights.sum()
            )


        # ====================================================
        # ACTION SPACE
        #
        # PPO receives normalized actions:
        #
        # [-1, 1]
        #
        # Internally:
        #
        # logits = 5 * action
        # ====================================================

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_assets,),
            dtype=np.float32
        )


        # ====================================================
        # OBSERVATION SPACE
        #
        # Historical standardized returns:
        #
        # lookback * n_assets
        #
        # PLUS:
        #
        # current portfolio weights:
        #
        # n_assets
        #
        # Total:
        #
        # lookback*n_assets + n_assets
        # ====================================================

        self.observation_dimension = (
            self.lookback * self.n_assets
            + self.n_assets
        )


        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                self.observation_dimension,
            ),
            dtype=np.float32
        )


        # ====================================================
        # INTERNAL STATE
        # ====================================================

        self.current_step = None

        self.weights = None

        self.portfolio_value = None

        self.history = []


    # ========================================================
    # RESET
    # ========================================================

    def reset(
        self,
        seed=None,
        options=None
    ):

        super().reset(
            seed=seed
        )


        self.current_step = (
            self.lookback
        )


        self.weights = (
            self.initial_weights.copy()
        )


        self.portfolio_value = 1.0


        self.history = []


        observation = (
            self._get_observation()
        )


        return observation, {}


    # ========================================================
    # OBSERVATION
    # ========================================================

    def _get_observation(self):

        start = (
            self.current_step
            - self.lookback
        )

        end = self.current_step


        # ----------------------------------------------------
        # Historical standardized returns
        # ----------------------------------------------------

        window = (
            self.observation_returns[
                start:end
            ]
        )


        return_weights = (
            window
            .reshape(-1)
        )


        # ----------------------------------------------------
        # Current portfolio weights
        #
        # This makes the state Markov with respect to
        # transaction costs and portfolio drift.
        # ----------------------------------------------------

        current_weights = (
            self.weights
        )


        observation = np.concatenate(
            [
                return_weights,
                current_weights
            ]
        )


        return observation.astype(
            np.float32
        )


    # ========================================================
    # ACTION -> PORTFOLIO WEIGHTS
    # ========================================================

    @staticmethod
    def _softmax(action):

        action = np.asarray(
            action,
            dtype=np.float64
        )


        # PPO action is in [-1,1]
        # Map to a moderate logit range.

        logits = (
            5.0 * action
        )


        logits = (
            logits
            - np.max(logits)
        )


        exp_logits = np.exp(
            logits
        )


        denominator = (
            exp_logits.sum()
        )


        if denominator <= 0:

            return (
                np.ones(len(action))
                / len(action)
            )


        weights = (
            exp_logits
            / denominator
        )


        return weights


    # ========================================================
    # STEP
    # ========================================================

    def step(self, action):

        # ----------------------------------------------------
        # Convert PPO action to target weights
        # ----------------------------------------------------

        target_weights = (
            self._softmax(action)
        )


        # ----------------------------------------------------
        # Actual weights BEFORE today's trade
        # ----------------------------------------------------

        pre_trade_weights = (
            self.weights.copy()
        )


        # ----------------------------------------------------
        # Turnover
        #
        # L1 distance between target and actual
        # pre-trade portfolio.
        # ----------------------------------------------------

        turnover = float(
            np.sum(
                np.abs(
                    target_weights
                    - pre_trade_weights
                )
            )
        )


        # ----------------------------------------------------
        # Transaction cost
        # ----------------------------------------------------

        transaction_cost = float(
            self.transaction_cost
            * turnover
        )


        # ----------------------------------------------------
        # RAW asset returns
        #
        # NEVER use standardized returns here.
        # ----------------------------------------------------

        asset_returns = (
            self.returns[
                self.current_step
            ]
        )


        # ----------------------------------------------------
        # Gross portfolio return
        # ----------------------------------------------------

        gross_return = float(
            np.dot(
                target_weights,
                asset_returns
            )
        )


        # ----------------------------------------------------
        # Net wealth growth
        # ----------------------------------------------------

        net_growth = (
            (1.0 + gross_return)
            *
            (1.0 - transaction_cost)
        )


        # Safety protection
        if net_growth <= 0:

            net_growth = 1e-12


        net_return = (
            net_growth - 1.0
        )


        # ----------------------------------------------------
        # Portfolio value
        # ----------------------------------------------------

        self.portfolio_value *= (
            net_growth
        )


        # ----------------------------------------------------
        # MARKET DRIFT
        #
        # After returns, target weights drift.
        # ----------------------------------------------------

        gross_denominator = (
            1.0 + gross_return
        )


        if gross_denominator > 0:

            post_return_weights = (

                target_weights
                * (
                    1.0
                    + asset_returns
                )
                / gross_denominator

            )

        else:

            post_return_weights = (
                target_weights.copy()
            )


        weight_sum = (
            post_return_weights.sum()
        )


        if weight_sum <= 0:

            post_return_weights = (
                target_weights.copy()
            )

        else:

            post_return_weights = (
                post_return_weights
                / weight_sum
            )


        # ----------------------------------------------------
        # Reward
        #
        # Transaction costs are already included.
        # ----------------------------------------------------

        reward = float(
            np.log(
                net_growth
            )
        )


        # ----------------------------------------------------
        # Date
        # ----------------------------------------------------

        if self.dates is not None:

            current_date = (
                self.dates[
                    self.current_step
                ]
            )

        else:

            current_date = (
                self.current_step
            )


        # ====================================================
        # RECORD HISTORY
        # ====================================================

        record = {

            "Date":
                current_date,

            "Gross_Return":
                gross_return,

            "Transaction_Cost":
                transaction_cost,

            "Net_Return":
                net_return,

            "Turnover":
                turnover,

            "Portfolio_Value":
                self.portfolio_value
        }


        for asset, weight in zip(
            RL_ASSETS,
            target_weights
        ):

            record[
                f"Target_Weight_{asset}"
            ] = float(weight)


        for asset, weight in zip(
            RL_ASSETS,
            post_return_weights
        ):

            record[
                f"Actual_Weight_{asset}"
            ] = float(weight)


        self.history.append(
            record
        )


        # ----------------------------------------------------
        # Update portfolio state
        # ----------------------------------------------------

        self.weights = (
            post_return_weights
        )


        # ----------------------------------------------------
        # Advance environment
        # ----------------------------------------------------

        self.current_step += 1


        terminated = (
            self.current_step
            >= len(self.returns)
        )


        truncated = False


        if terminated:

            next_observation = np.zeros(
                self.observation_space.shape,
                dtype=np.float32
            )

        else:

            next_observation = (
                self._get_observation()
            )


        # ====================================================
        # INFO
        # ====================================================

        info = {

            "target_weights":
                target_weights.copy(),

            "pre_trade_weights":
                pre_trade_weights.copy(),

            "actual_weights":
                post_return_weights.copy(),

            "gross_return":
                gross_return,

            "transaction_cost":
                transaction_cost,

            "net_return":
                net_return,

            "turnover":
                turnover,

            "portfolio_value":
                self.portfolio_value
        }


        return (
            next_observation,
            reward,
            terminated,
            truncated,
            info
        )


    # ========================================================
    # HISTORY
    # ========================================================

    def get_history(self):

        return pd.DataFrame(
            self.history
        )


# Original notebook cell 645
# Dependencies: PPOPortfolioEnv, PPO_LOOKBACK, PPO_TRANSACTION_COST, train_observation_returns, train_raw_returns, train_returns
def make_training_env():

    return PPOPortfolioEnv(

        returns=(
            train_raw_returns.values
        ),

        observation_returns=(
            train_observation_returns.values
        ),

        lookback=PPO_LOOKBACK,

        transaction_cost=PPO_TRANSACTION_COST,

        dates=train_returns.index
    )


# Original notebook cell 648
# Dependencies: RL_ASSETS, np, pd
def simulate_rebalanced_strategy(
    returns,
    target_weights,
    transaction_cost=0.001,
    initial_weights=None
):

    returns = returns[
        RL_ASSETS
    ].copy()

    n_assets_local = len(
        RL_ASSETS
    )

    target_weights = np.asarray(
        target_weights,
        dtype=float
    )

    target_weights = (
        target_weights
        / target_weights.sum()
    )

    if initial_weights is None:

        initial_weights = (
            np.ones(n_assets_local)
            / n_assets_local
        )

    else:

        initial_weights = np.asarray(
            initial_weights,
            dtype=float
        )

        initial_weights = (
            initial_weights
            / initial_weights.sum()
        )


    current_weights = (
        initial_weights.copy()
    )

    portfolio_value = 1.0

    history = []


    for date, row in returns.iterrows():

        asset_returns = (
            row.values.astype(float)
        )


        # ----------------------------------------------------
        # Trade toward target
        # ----------------------------------------------------

        turnover = np.sum(
            np.abs(
                target_weights
                - current_weights
            )
        )


        cost = (
            transaction_cost
            * turnover
        )


        # ----------------------------------------------------
        # Portfolio return
        # ----------------------------------------------------

        gross_return = float(
            np.dot(
                target_weights,
                asset_returns
            )
        )


        # Exact net growth
        net_growth = (
            (1 + gross_return)
            * (1 - cost)
        )


        net_return = (
            net_growth - 1
        )


        portfolio_value *= (
            net_growth
        )


        # ----------------------------------------------------
        # Weight drift
        # ----------------------------------------------------

        denominator = (
            1 + gross_return
        )


        post_return_weights = (

            target_weights
            * (1 + asset_returns)
            / denominator

        )


        post_return_weights = (
            post_return_weights
            / post_return_weights.sum()
        )


        history.append({

            "Date":
                date,

            "Gross_Return":
                gross_return,

            "Transaction_Cost":
                cost,

            "Net_Return":
                net_return,

            "Turnover":
                turnover,

            "Portfolio_Value":
                portfolio_value
        })


        current_weights = (
            post_return_weights
        )


    return pd.DataFrame(
        history
    )
