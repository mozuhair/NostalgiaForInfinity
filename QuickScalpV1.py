# --- Imports ---
from freqtrade.strategy import IStrategy, CategoricalParameter, DecimalParameter, IntParameter
import talib.abstract as ta
import freqtrade.vendor.qtpylib.indicators as qtpylib
import pandas as pd
from pandas import DataFrame
import numpy as np # noqa, often used in strategies

# Technical Analysis library
# You may need to install it: pip install TA-Lib-bin (if not already in your Freqtrade setup)

class QuickScalpV1(IStrategy):
    """
    QuickScalpV1: A high-frequency scalping strategy for Freqtrade.
    Aims for a high number of trades with a high win rate on small profit targets.

    Disclaimer:
    - For educational purposes. Highly risky.
    - Transaction fees and slippage will CRITICALLY impact profitability.
    - Thorough backtesting and paper trading are essential.
    """

    # Strategy interface version - attribute needed.
    INTERFACE_VERSION = 3

    # --- Strategy Configuration ---

    # Minimal ROI (Return on Investment) table.
    # Takes profit as soon as the defined percentage is reached.
    # Example: Take profit at 0.3% after 0 minutes in the trade.
    minimal_roi = {
        "0": 0.003  # 0.3% profit target
    }

    # Stoploss.
    # This is a hard stoploss. If the price drops by this percentage, the trade is closed.
    stoploss = -0.002  # 0.2% stoploss

    # Trailing stop (optional, disabled by default for simplicity in V1 scalping)
    trailing_stop = False
    # trailing_stop_positive = 0.001  # Trail if 0.1% profit is reached
    # trailing_stop_positive_offset = 0.0015 # Trail stop by 0.15% below current price
    # trailing_only_offset_is_reached = True

    # Timeframe: 1-minute for high frequency
    timeframe = '1m'

    # Run "populate_indicators()" only for new candle.
    process_only_new_candles = True

    # These values can be overridden in the config.
    use_exit_signal = True  # Allow custom exit signals via populate_exit_trend
    exit_profit_only = False  # Allow exits at a loss if custom signal triggers
    ignore_roi_if_entry_signal = False # Do not ignore ROI if a new entry signal appears

    # Number of candles the strategy requires before producing valid signals.
    # Should be at least the longest lookback period of your indicators.
    # e.g., if using EMA(20), RSI(14), BB(20), Volume MA(30), then 30.
    startup_candle_count: int = 30

    # Optional order types. Using limit orders can help manage slippage for scalping.
    # Stoploss should be market to ensure execution.
    order_types = {
        'entry': 'limit',
        'exit': 'limit',
        'stoploss': 'market',
        'stoploss_on_exchange': True # Try to place stoploss on exchange if supported
    }

    # Time in force for orders
    order_time_in_force = {
        'entry': 'gtc', # Good 'Til Canceled
        'exit': 'gtc'
    }

    # --- Hyperparameters ---
    # These parameters can be optimized using Freqtrade's hyperopt module.

    # Entry hyperparameters
    buy_ema_fast_period = IntParameter(3, 10, default=5, space="buy", optimize=True)
    buy_ema_slow_period = IntParameter(8, 25, default=10, space="buy", optimize=True)
    buy_rsi_period = IntParameter(5, 15, default=7, space="buy", optimize=True)
    buy_rsi_entry_limit = IntParameter(60, 85, default=70, space="buy", optimize=True) # RSI not *above* this to buy
    
    buy_bb_period = IntParameter(8, 25, default=10, space="buy", optimize=True)
    buy_bb_stddev = DecimalParameter(1.5, 3.0, default=2.0, space="buy", optimize=True)
    
    buy_volume_factor = DecimalParameter(1.1, 3.0, default=1.5, space="buy", optimize=True) # e.g. 1.5 means 50% above avg
    buy_volume_window = IntParameter(20, 50, default=30, space="buy", optimize=True) # For volume moving average

    # Exit hyperparameters (primarily for custom exit signals, not the main ROI/stoploss)
    # sell_rsi_exit_limit = IntParameter(65, 85, default=75, space="sell", optimize=True)


    # --- Plotting Configuration (Optional) ---
    # Defines how indicators are shown on FreqUI plots.
    plot_config = {
        'main_plot': {
            'ema_fast': {'color': 'red', 'fill_to': 'ema_slow', 'fill_label': 'EMA Spread', 'fill_alpha': 0.25},
            'ema_slow': {'color': 'blue'},
            'bb_middleband': {'color': 'olive', 'linestyle': '--'}, # Bollinger Mid
            'bb_upperband': {'color': 'hotpink'},                     # Bollinger Upper
            'bb_lowerband': {'color': 'hotpink'},                     # Bollinger Lower
        },
        'subplots': {
            "RSI": {
                'rsi': {'color': 'purple'},
                # Lines to visualize RSI limits
                'rsi_buy_limit_line': {'color': 'grey', 'linestyle': '--'}, # Value set dynamically
                'rsi_general_oversold': {'value': 30, 'color': 'grey', 'linestyle': ':'},
            },
            "Volume": {
                'volume': {'color': 'grey', 'type': 'bar'},
                'volume_mean_slow': {'color': 'orange'}
            }
        }
    }

    # --- Indicator Population ---
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Adds all necessary indicators to the dataframe.
        """
        # Dynamically set the RSI buy limit line in plot_config for visualization
        if self.plot_config and 'subplots' in self.plot_config and 'RSI' in self.plot_config['subplots']:
            self.plot_config['subplots']['RSI']['rsi_buy_limit_line']['value'] = self.buy_rsi_entry_limit.value

        # Exponential Moving Averages (EMAs)
        dataframe['ema_fast'] = ta.EMA(dataframe, timeperiod=self.buy_ema_fast_period.value)
        dataframe['ema_slow'] = ta.EMA(dataframe, timeperiod=self.buy_ema_slow_period.value)

        # Relative Strength Index (RSI)
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=self.buy_rsi_period.value)

        # Bollinger Bands (BB)
        # Using 'close' price for BB calculation. qtpylib.typical_price(dataframe) can also be used.
        bollinger = qtpylib.bollinger_bands(dataframe['close'], window=self.buy_bb_period.value, stds=self.buy_bb_stddev.value)
        dataframe['bb_lowerband'] = bollinger['lower']
        dataframe['bb_middleband'] = bollinger['mid']
        dataframe['bb_upperband'] = bollinger['upper']
        
        # Volume Moving Average
        dataframe['volume_mean_slow'] = dataframe['volume'].rolling(
            window=self.buy_volume_window.value,
            min_periods=1 # Ensure it calculates even with fewer than window candles at the start
        ).mean()

        return dataframe

    # --- Entry (Buy) Logic ---
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Based on TA indicators, sets the 'enter_long' column to 1 when entry conditions are met.
        """
        conditions = [] # Stores each set of buy conditions

        # --- Main Entry Signal Condition ---
        # Condition 1: EMA Crossover, RSI confirmation, Bollinger confirmation, Volume confirmation
        main_entry_signal = (
            (qtpylib.crossed_above(dataframe['ema_fast'], dataframe['ema_slow'])) &  # Fast EMA crosses above Slow EMA
            (dataframe['rsi'] < self.buy_rsi_entry_limit.value) &  # RSI is not overbought (e.g., < 70-75)
            (dataframe['close'] > dataframe['bb_middleband']) &  # Price is above the middle Bollinger Band
            (dataframe['volume'] > dataframe['volume_mean_slow'] * self.buy_volume_factor.value) & # Volume surge
            (dataframe['volume'] > 0)  # Ensure there is some volume
        )
        conditions.append(main_entry_signal)
        
        # --- (Example) Add more entry conditions sets here if desired ---
        # e.g., a mean reversion entry:
        # mean_reversion_entry = (
        #     (qtpylib.crossed_above(dataframe['close'], dataframe['bb_lowerband'])) &
        #     (dataframe['rsi'] < 30) & # RSI indicates oversold
        #     (dataframe['volume'] > dataframe['volume_mean_slow'] * self.buy_volume_factor.value)
        # )
        # conditions.append(mean_reversion_entry)

        # If there are any conditions defined, combine them with OR logic
        # (i.e., if ANY of the condition sets are true, it's an entry signal)
        if conditions:
            final_entry_conditions = pd.Series(False, index=dataframe.index)
            for cond in conditions:
                final_entry_conditions = final_entry_conditions | cond
            dataframe.loc[final_entry_conditions, 'enter_long'] = 1
        else:
            # No conditions met or defined
            dataframe.loc[:, 'enter_long'] = 0
            
        return dataframe

    # --- Exit (Sell) Logic ---
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Based on TA indicators, sets the 'exit_long' column to 1 when custom exit conditions are met.
        This is for exits OTHER than ROI or stoploss.
        """
        conditions = [] # Stores each set of sell conditions

        # --- Main Custom Exit Signal ---
        # Condition 1: EMA crosses back down (potential trend reversal)
        ema_cross_exit_signal = (
            (qtpylib.crossed_below(dataframe['ema_fast'], dataframe['ema_slow'])) &
            (dataframe['volume'] > 0)  # Ensure there is some volume
        )
        conditions.append(ema_cross_exit_signal)

        # --- (Example) Add more custom exit conditions here if desired ---
        # e.g., RSI becomes very overbought (could be a take profit if ROI isn't hit)
        # rsi_overbought_exit = (
        #     (dataframe['rsi'] > self.sell_rsi_exit_limit.value) & # e.g. RSI > 75
        #     (dataframe['close'] > dataframe['open']) # Optionally, only if candle is green
        # )
        # conditions.append(rsi_overbought_exit)

        if conditions:
            final_exit_conditions = pd.Series(False, index=dataframe.index)
            for cond in conditions:
                final_exit_conditions = final_exit_conditions | cond
            dataframe.loc[final_exit_conditions, 'exit_long'] = 1
        else:
            dataframe.loc[:, 'exit_long'] = 0
            
        return dataframe