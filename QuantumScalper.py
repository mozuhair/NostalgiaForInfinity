# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file
# --- Do not remove these libs ---
import logging
import pandas as pd
import pandas_ta as pta
from functools import reduce
from typing import Optional

from freqtrade.strategy.interface import IStrategy
from freqtrade.enums import CandleType
from freqtrade.persistence import Trade
from datetime import datetime, timedelta

# --------------------------------
# Add your lib to import here
# import talib.abstract as ta
# import numpy as np

log = logging.getLogger(__name__)

class QuantumScalper(IStrategy):
    """
    QuantumScalper: Designed for extremely high frequency and high win rate on micro-price movements.
    Focuses on quick entries and even quicker exits with ultra-tight profit and stop targets.
    No averaging down or rebuys.
    """

    # Strategy interface version - allow new features as they are implemented
    strategy_version = 2

    # Optimal timeframe for the strategy. Lower timeframes increase trade frequency.
    # Freqtrade typically supports 1m as the lowest standard timeframe.
    timeframe = '1m'

    # Can this strategy trade with informative pairs (these will be loaded in addition to the pair directly traded)?
    informative_pairs = []

    # Native timeframes are not supported for this strategy type, as we are already on the lowest granularity.
    # If using higher granularity data for confirmation, it defeats the "quantum" speed.

    # Minimal ROI designed for scalping, very low profit targets.
    # Set to a higher value to ensure quick exits for small gains.
    minimal_roi = {
        "0": 0.001,  # Target 0.1% profit almost instantly
    }

    # Stoploss: Extremely tight stoploss is crucial for a high win rate.
    # One large loss can wipe out many small wins.
    stoploss = -0.0005  # -0.05% stoploss - cut losses very fast

    # Trailing stop: Not suitable for ultra-scalping, as it introduces latency in exits.
    trailing_stop = False
    trailing_stop_positive = None
    trailing_stop_positive_offset = 0.0
    trailing_only_offset_is_reached = False

    # Optimal ticker interval for populating indicators.
    # This strategy will not use additional informative timeframes.
    # process_only_candle_type = CandleType.Spot # Or Futures, depending on desired market

    # Run "populate_indicators()" a certain number of times before executing trade.
    # This setting doesn't typically apply to very fast scalping where immediacy is key.
    startup_candle_count = 10

    # These values can be overridden in the config.json
    # stake_currency = "USDT"
    # pair_whitelist = [
    #     "BTC/USDT", "ETH/USDT", # Highly liquid pairs for minimal slippage
    # ]

    # Custom parameters for the strategy
    # Set to high number to allow many trades per pair
    # max_open_trades = 10 

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Adds indicators to the dataframe.
        """
        # --- Extremely Short-Period Momentum Indicators ---
        # 1-period Rate of Change (ROC) for immediate momentum detection
        dataframe['roc_1'] = pta.roc(dataframe['close'], length=1)

        # Very Fast Exponential Moving Average (EMA) for mean reversion checks
        dataframe['ema_3'] = pta.ema(dataframe['close'], length=3)

        # Volume change for detecting sudden spikes
        dataframe['volume_delta'] = dataframe['volume'].diff()
        dataframe['avg_volume_5'] = dataframe['volume'].rolling(window=5).mean()

        # Simple RSI for micro overbought/oversold signals
        dataframe['rsi_2'] = pta.rsi(dataframe['close'], length=2)

        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Defines the entry conditions for the strategy.
        """
        conditions = []

        # Condition 1: Micro-Momentum Burst
        # Price is breaking out with a very fast ROC and a significant volume increase
        conditions.append(dataframe['roc_1'] > 0.0005)  # Price increased by 0.05% in 1 min
        conditions.append(dataframe['volume_delta'] > (dataframe['avg_volume_5'] * 0.5)) # Volume increased by 50% from average

        # Condition 2: Quick Reversion from a very slight dip/spike
        # Price slightly below EMA, and micro-RSI indicates temporary oversold (for long)
        # Add 'or' conditions here for different short-term opportunities
        # e.g., conditions.append(
        #     (dataframe['close'] < dataframe['ema_3'] * 0.9995) & # Small dip
        #     (dataframe['rsi_2'] < 20) & # Micro oversold
        #     (dataframe['volume_delta'] > 0) # Still some buying volume
        # )

        # Combine conditions for entry
        if conditions:
            dataframe.loc[
                reduce(lambda x, y: x & y, conditions),
                'enter_long'] = 1

        # No short entries for this initial version, focusing on long scalps for simplicity.
        # Short entries would mirror the long logic.
        # dataframe.loc[
        #     (dataframe['roc_1'] < -0.0005) &
        #     (dataframe['volume_delta'] < -(dataframe['avg_volume_5'] * 0.5)),
        #     'enter_short'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Defines the exit conditions for the strategy.
        """
        # No specific technical exit conditions beyond minimal_roi and stoploss
        # as exits are managed by custom_exit for time-based and fixed targets.
        return dataframe

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        """
        Custom exit logic, emphasizing fast exits.
        """
        # 1. Fixed Micro-Profit Target (already handled by minimal_roi, but can be fine-tuned here)
        # If the minimal_roi is hit, Freqtrade will automatically exit.
        # You could add more aggressive profit-taking here for even quicker exits,
        # e.g., if current_profit >= self.minimal_roi["0"] * 0.8: return "quick_profit_80pct"

        # 2. Ultra-Tight Stop-Loss (already handled by stoploss setting)
        # If the stoploss is hit, Freqtrade will automatically exit.
        # You could add logic for dynamic stop-loss adjustment based on time or volatility.

        # 3. Strict Time-Based Exit
        # Exit if the trade has been open for too long, regardless of profit/loss.
        # This prevents trades from lingering and tying up capital.
        # Max trade duration in seconds (e.g., 2 minutes)
        max_trade_duration_seconds = 120 
        
        if (current_time - trade.open_date_utc).total_seconds() > max_trade_duration_seconds:
            log.info(f"Closing trade {trade.pair} due to max duration ({max_trade_duration_seconds}s) reached.")
            return 'time_based_exit'

        # 4. Volume Decay Exit
        # If the volume drops significantly after entry, momentum might be gone.
        # Requires access to the latest candle data, which can be passed via kwargs or accessed globally.
        # For this example, we'll assume `dataframe` from `populate_indicators` is not directly accessible here.
        # In a real scenario, you'd need to pass it or re-calculate.
        # Example (conceptual, requires current candle data):
        # latest_volume = dataframe.iloc[-1]['volume']
        # avg_volume_after_entry = dataframe.loc[trade.open_date_utc:]['volume'].rolling(window=5).mean().iloc[-1]
        # if (current_time - trade.open_date_utc).total_seconds() > 30 and latest_volume < (avg_volume_after_entry * 0.5):
        #     log.info(f"Closing trade {trade.pair} due to volume decay.")
        #     return 'volume_decay_exit'

        return None # No custom exit signal