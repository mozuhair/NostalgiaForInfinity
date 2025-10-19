# --- Imports ---
from freqtrade.strategy import IStrategy, CategoricalParameter, DecimalParameter, IntParameter
import talib.abstract as ta
import freqtrade.vendor.qtpylib.indicators as qtpylib
import pandas as pd
from pandas import DataFrame
import numpy as np # noqa

class QuickScalpV2(IStrategy):
    """
    QuickScalpV2: An enhanced high-frequency scalping strategy for Freqtrade.
    Builds on V1 by adding optional custom exits and configurable trailing stop-loss.

    Disclaimer:
    - For educational purposes. Highly risky.
    - Transaction fees and slippage will CRITICALLY impact profitability.
    - Thorough backtesting and hyperparameter optimization are essential.
    """

    # Strategy interface version
    INTERFACE_VERSION = 3

    # --- Core Scalping Configuration (same as V1) ---
    minimal_roi = {"0": 0.003}  # Target 0.3% profit
    stoploss = -0.002          # Stop at 0.2% loss
    timeframe = '1m'
    process_only_new_candles = True
    use_exit_signal = True      # Enables populate_exit_trend to be called by Freqtrade
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    startup_candle_count: int = 30 # Based on default indicator lookback periods

    order_types = {
        'entry': 'limit',
        'exit': 'limit',
        'stoploss': 'market',
        'stoploss_on_exchange': True
    }
    order_time_in_force = {'entry': 'gtc', 'exit': 'gtc'}

    # --- V2: New Hyperparameters ---
    use_v2_custom_exit = CategoricalParameter(
        [True, False], default=True, space="sell", optimize=True,
    )

    use_trailing_stop_loss = CategoricalParameter(
        [True, False], default=False, space="sell", optimize=True,
    )
    tsl_profit_trigger = DecimalParameter(
        0.001, 0.01, default=0.003, decimals=4, space="sell", optimize=True,
    )
    tsl_offset_value = DecimalParameter(
        0.0005, 0.005, default=0.0015, decimals=4, space="sell", optimize=True,
    )

    # --- Entry Hyperparameters (from V1) ---
    buy_ema_fast_period = IntParameter(3, 10, default=5, space="buy", optimize=True)
    buy_ema_slow_period = IntParameter(8, 25, default=10, space="buy", optimize=True)
    buy_rsi_period = IntParameter(5, 15, default=7, space="buy", optimize=True)
    buy_rsi_entry_limit = IntParameter(60, 85, default=70, space="buy", optimize=True)
    buy_bb_period = IntParameter(8, 25, default=10, space="buy", optimize=True)
    buy_bb_stddev = DecimalParameter(1.5, 3.0, default=2.0, space="buy", optimize=True)
    buy_volume_factor = DecimalParameter(1.1, 3.0, default=1.5, space="buy", optimize=True)
    buy_volume_window = IntParameter(20, 50, default=30, space="buy", optimize=True)

    # --- Plotting Configuration (same as V1) ---
    plot_config = {
        'main_plot': {
            'ema_fast': {'color': 'red', 'fill_to': 'ema_slow', 'fill_label': 'EMA Spread', 'fill_alpha': 0.25},
            'ema_slow': {'color': 'blue'},
            'bb_middleband': {'color': 'olive', 'linestyle': '--'},
            'bb_upperband': {'color': 'hotpink'},
            'bb_lowerband': {'color': 'hotpink'},
        },
        'subplots': {
            "RSI": {
                'rsi': {'color': 'purple'},
                'rsi_buy_limit_line': {'color': 'grey', 'linestyle': '--'}, # Value set in populate_indicators
                'rsi_general_oversold': {'value': 30, 'color': 'grey', 'linestyle': ':'},
            },
            "Volume": {
                'volume': {'color': 'grey', 'type': 'bar'},
                'volume_mean_slow': {'color': 'orange'}
            }
        }
    }

    # --- Dynamically Configure Freqtrade's Trailing Stop-Loss ---
    # These properties override the class-level attributes Freqtrade uses for TSL.
    @property
    def trailing_stop(self) -> bool:
        return self.use_trailing_stop_loss.value

    @property
    def trailing_stop_positive(self) -> float | None:
        if self.use_trailing_stop_loss.value:
            return self.tsl_profit_trigger.value
        return None # Important: Freqtrade expects None if trailing_stop is False

    @property
    def trailing_stop_positive_offset(self) -> float | None:
        if self.use_trailing_stop_loss.value:
            # This is the distance the stop is placed below the price when TSL is active.
            # It must be a positive value.
            return self.tsl_offset_value.value
        return None # Important: Freqtrade expects None if trailing_stop is False

    @property
    def trailing_only_offset_is_reached(self) -> bool:
        # If true, TSL only activates once trailing_stop_positive profit is reached.
        if self.use_trailing_stop_loss.value:
            return True
        return False

    # --- Indicator Population (same as V1) ---
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.plot_config and 'subplots' in self.plot_config and 'RSI' in self.plot_config['subplots']:
            self.plot_config['subplots']['RSI']['rsi_buy_limit_line']['value'] = self.buy_rsi_entry_limit.value

        dataframe['ema_fast'] = ta.EMA(dataframe, timeperiod=self.buy_ema_fast_period.value)
        dataframe['ema_slow'] = ta.EMA(dataframe, timeperiod=self.buy_ema_slow_period.value)
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=self.buy_rsi_period.value)
        bollinger = qtpylib.bollinger_bands(dataframe['close'], window=self.buy_bb_period.value, stds=self.buy_bb_stddev.value)
        dataframe['bb_lowerband'] = bollinger['lower']
        dataframe['bb_middleband'] = bollinger['mid']
        dataframe['bb_upperband'] = bollinger['upper']
        dataframe['volume_mean_slow'] = dataframe['volume'].rolling(
            window=self.buy_volume_window.value, min_periods=1).mean()
        return dataframe

    # --- Entry (Buy) Logic (same as V1) ---
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        conditions = []
        main_entry_signal = (
            (qtpylib.crossed_above(dataframe['ema_fast'], dataframe['ema_slow'])) &
            (dataframe['rsi'] < self.buy_rsi_entry_limit.value) &
            (dataframe['close'] > dataframe['bb_middleband']) &
            (dataframe['volume'] > dataframe['volume_mean_slow'] * self.buy_volume_factor.value) &
            (dataframe['volume'] > 0)
        )
        conditions.append(main_entry_signal)

        if conditions:
            final_entry_conditions = pd.Series(False, index=dataframe.index)
            for cond in conditions:
                final_entry_conditions = final_entry_conditions | cond
            dataframe.loc[final_entry_conditions, 'enter_long'] = 1
        else:
            dataframe.loc[:, 'enter_long'] = 0
        return dataframe

    # --- Exit (Sell) Logic (V2 Update) ---
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        conditions = []

        # V2: Only apply custom exit if the hyperparameter is True
        if self.use_v2_custom_exit.value:
            # Original EMA cross-below signal from V1
            ema_cross_exit_signal = (
                (qtpylib.crossed_below(dataframe['ema_fast'], dataframe['ema_slow'])) &
                (dataframe['volume'] > 0)  # Basic check for market activity
            )
            conditions.append(ema_cross_exit_signal)

            # You could add more refined custom exit signals here, controlled by other hyperparameters.
            # For example, an exit if RSI shows strong reversal/weakness:
            # rsi_weakness_threshold = IntParameter(35, 50, default=40, space="sell", optimize=True)
            # if dataframe['rsi'] < rsi_weakness_threshold.value:
            #     conditions.append(dataframe['rsi'] < rsi_weakness_threshold.value)

        if conditions: # If any custom exit conditions are defined and active
            final_exit_conditions = pd.Series(False, index=dataframe.index)
            for cond in conditions:
                final_exit_conditions = final_exit_conditions | cond
            dataframe.loc[final_exit_conditions, 'exit_long'] = 1
        else: # No custom_exit active via hyperparameter, or no custom conditions met
            dataframe.loc[:, 'exit_long'] = 0
            
        return dataframe