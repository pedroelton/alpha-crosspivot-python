from crosspivot_bot import CrossPivotBot, BotConfig
import MetaTrader5 as mt5
import time

def main():
    cfg = BotConfig(
        symbol="US500",                 # or XAUUSD / whatever you want to test
        timeframe=mt5.TIMEFRAME_M15,
        poll_seconds=5,
    )

    bot = CrossPivotBot(cfg)
    bot.initialize()

    print("[BOT] Alpha CrossPivot Python loop started.")
    try:
        while True:
            bot.on_new_bar()
            time.sleep(cfg.poll_seconds)
    except KeyboardInterrupt:
        print("[BOT] Stopped by user.")
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    main()
