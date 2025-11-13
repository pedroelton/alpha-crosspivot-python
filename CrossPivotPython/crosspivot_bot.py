from dataclasses import dataclass
from datetime import datetime
import time

import numpy as np
import pandas as pd
import MetaTrader5 as mt5


@dataclass
class BotConfig:
    symbol: str = "US500"                     # adjust to what you're testing
    timeframe: int = mt5.TIMEFRAME_M5
    poll_seconds: int = 5                    # how often to check for a new bar

    # MA inputs
    InpMAPerFast: int = 3
    InpMAPerMid: int = 20
    InpMAPerSlow: int = 150

    # Setup / filters
    UseStrictSeq: bool = True
    UseCloseBreakout: bool = False
    RequireVs150: bool = True
    UseADXFilter: bool = True
    ADXPeriod: int = 14
    ADXThreshold: float = 20.0
    ExitOnOppCross: bool = True

    # Pending stops
    UsePendingStops: bool = True
    EntryBufferPoints: int = 0

    # Pivots
    UseAdaptiveR: bool = True
    BaseR: int = 5
    MinR: int = 3
    MaxR: int = 12
    AtrPeriod: int = 14
    ProminenceK_ATR: float = 1.0
    EnforceNoHigherHigh: bool = True
    EnforceNoLowerLow: bool = True
    ScanBars: int = 500

    # Risk / TP
    InpRiskPct: float = 1.0
    FixedLot: float = 0.01
    SLBufferPoints: int = 10
    InpRmultipleTP: float = 2.0
    AllowLong: bool = True
    AllowShort: bool = True
    OnlyOnePos: bool = True
    Magic: int = 20251105


class CrossPivotBot:
    def __init__(self, cfg: BotConfig):
        self.cfg = cfg
        self.last_bar_time: datetime | None = None
        self.last_up_time: datetime | None = None
        self.last_dn_time: datetime | None = None
        self.pend_long_ticket: int | None = None
        self.pend_short_ticket: int | None = None

        self.symbol_info = None
        self.point: float | None = None
        self.digits: int | None = None

    # ========= INIT / CONNECTION =========

    def initialize(self):
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

        self.symbol_info = mt5.symbol_info(self.cfg.symbol)
        if self.symbol_info is None:
            raise RuntimeError(f"Symbol {self.cfg.symbol} not found")

        if not self.symbol_info.visible:
            if not mt5.symbol_select(self.cfg.symbol, True):
                raise RuntimeError(f"Symbol {self.cfg.symbol} not visible and cannot be selected")

        self.point = self.symbol_info.point
        self.digits = self.symbol_info.digits

        acc = mt5.account_info()
        print(f"[INIT] Symbol={self.cfg.symbol} TF={self.cfg.timeframe} Digits={self.digits}")
        if acc:
            print(f"[INIT] Account={acc.login} Balance={acc.balance}")

    # ========= BASIC HELPERS =========

    def position_open_for_symbol(self) -> bool:
        if not self.cfg.OnlyOnePos:
            return False
        positions = mt5.positions_get(symbol=self.cfg.symbol)
        if positions is None:
            return False
        for p in positions:
            if p.magic == self.cfg.Magic:
                return True
        return False

    def get_own_position(self):
        positions = mt5.positions_get(symbol=self.cfg.symbol)
        if positions is None:
            return None
        for p in positions:
            if p.magic == self.cfg.Magic:
                return p
        return None

    def close_open_position_if_any(self) -> bool:
        pos = self.get_own_position()
        if pos is None:
            return False

        tick = mt5.symbol_info_tick(self.cfg.symbol)
        if pos.type == mt5.POSITION_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask

        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.cfg.symbol,
            "volume": pos.volume,
            "type": order_type,
            "position": pos.ticket,
            "price": price,
            "deviation": 20,
            "magic": self.cfg.Magic,
            "comment": "CP-EXIT",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_RETURN,
        }
        res = mt5.order_send(req)
        if res.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"[EXIT] Failed to close ticket={pos.ticket} ret={res.retcode}")
            return False

        print(f"[EXIT] Closed ticket={pos.ticket}")
        return True

    def cancel_pending(self, ticket: int | None) -> bool:
        if ticket is None:
            return False
        orders = mt5.orders_get(ticket=ticket)
        if orders is None or len(orders) == 0:
            return False

        req = {
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": ticket,
        }
        res = mt5.order_send(req)
        if res.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED):
            print(f"[PEND] CancelPending failed ticket={ticket} ret={res.retcode}")
            return False

        print(f"[PEND] Cancelled ticket={ticket}")
        return True

    # ========= RISK / LOTS =========

    def calc_lots_by_risk(self, sl_price: float, entry_price: float) -> float:
        if self.cfg.InpRiskPct <= 0:
            return self.cfg.FixedLot

        acc = mt5.account_info()
        if acc is None:
            print("[RISK] Account info unavailable, using FixedLot")
            return self.cfg.FixedLot

        balance = acc.balance
        risk_money = balance * (self.cfg.InpRiskPct / 100.0)

        tick_value = self.symbol_info.trade_tick_value
        tick_size = self.symbol_info.trade_tick_size

        dist = abs(entry_price - sl_price)
        if dist <= 0 or self.point is None:
            return self.cfg.FixedLot

        points = dist / self.point
        val_per_point_per_lot = tick_value / (tick_size / self.point)
        loss_per_lot = points * val_per_point_per_lot
        if loss_per_lot <= 0:
            return self.cfg.FixedLot

        lots = risk_money / loss_per_lot
        step = self.symbol_info.volume_step
        min_l = self.symbol_info.volume_min
        max_l = self.symbol_info.volume_max

        lots = (lots // step) * step
        lots = max(min_l, min(max_l, lots))
        return lots

    # ========= INDICATORS =========

    @staticmethod
    def compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
        high = df["high"]
        low = df["low"]
        close = df["close"]

        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr

    @staticmethod
    def compute_adx(df: pd.DataFrame, period: int) -> pd.Series:
        high = df["high"]
        low = df["low"]
        close = df["close"]

        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        plus_dm = pd.Series(plus_dm, index=df.index)
        minus_dm = pd.Series(minus_dm, index=df.index)

        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = tr.ewm(alpha=1 / period, adjust=False).mean()
        plus_di = 100 * (plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        dx = dx.replace([np.inf, -np.inf], 0).fillna(0)

        adx = dx.ewm(alpha=1 / period, adjust=False).mean()
        return adx

    def compute_r_window(self, atr_value: float) -> int:
        if self.point is None:
            return self.cfg.BaseR

        if self.cfg.UseAdaptiveR:
            if atr_value <= 0:
                base = self.cfg.BaseR
            else:
                ticks = atr_value / self.point
                base = int(round(6.0 * ticks))
            return max(self.cfg.MinR, min(self.cfg.MaxR, base))
        else:
            return max(self.cfg.MinR, min(self.cfg.MaxR, self.cfg.BaseR))

    # ========= PIVOT SCAN =========

    def find_last_confirmed_pivots(self, df: pd.DataFrame):
        n = len(df)
        if n < (self.cfg.MaxR + 3):
            return None, -1, None, -1

        last_index = n - 1
        max_back = min(self.cfg.ScanBars, n - 2)

        lastPH, phAgo = None, -1
        lastPL, plAgo = None, -1

        for i in range(last_index - 1, last_index - 1 - max_back, -1):
            if i <= 0 or i >= n - 1:
                continue

            atr_i = df["atr"].iloc[i]
            R = self.compute_r_window(atr_i)

            if i - R < 0 or i + R > last_index:
                continue

            hi = df["high"].iloc[i]
            lo = df["low"].iloc[i]

            window_highs = df["high"].iloc[i - R : i + R + 1]
            window_lows = df["low"].iloc[i - R : i + R + 1]

            is_local_high = hi == window_highs.max()
            is_local_low = lo == window_lows.min()

            after_lows = df["low"].iloc[i + 1 : i + 1 + R]
            after_highs = df["high"].iloc[i + 1 : i + 1 + R]

            min_after = after_lows.min()
            max_after = after_highs.max()

            need_move = self.cfg.ProminenceK_ATR * atr_i if not np.isnan(atr_i) else 0.0

            pass_high = (
                is_local_high
                and (need_move <= 0.0 or (hi - min_after >= need_move))
                and (not self.cfg.EnforceNoHigherHigh or (max_after <= hi))
            )
            pass_low = (
                is_local_low
                and (need_move <= 0.0 or (max_after - lo >= need_move))
                and (not self.cfg.EnforceNoLowerLow or (min_after >= lo))
            )

            bars_ago = last_index - i

            if pass_high and phAgo == -1:
                lastPH = hi
                phAgo = bars_ago
            if pass_low and plAgo == -1:
                lastPL = lo
                plAgo = bars_ago

            if phAgo != -1 and plAgo != -1:
                break

        return lastPH, phAgo, lastPL, plAgo

    # ========= PENDING STOP =========

    def place_pending_stop(self, is_long: bool, entry: float, sl: float, tp: float):
        lots = self.calc_lots_by_risk(sl_price=sl, entry_price=entry)
        if lots <= 0:
            print("[ORDER] Lots <= 0, skip pending")
            return None

        order_type = mt5.ORDER_TYPE_BUY_STOP if is_long else mt5.ORDER_TYPE_SELL_STOP
        comment = "CP-BuyStop" if is_long else "CP-SellStop"

        req = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": self.cfg.symbol,
            "volume": lots,
            "type": order_type,
            "price": entry,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": self.cfg.Magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_RETURN,
        }

        res = mt5.order_send(req)
        if res.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED):
            print(f"[ORDER] Pending failed ret={res.retcode} entry={entry} sl={sl} tp={tp}")
            return None

        print(f"[ORDER] Placed {comment} ticket={res.order} lots={lots} entry={entry} sl={sl} tp={tp}")
        return res.order

    # ========= CORE BAR LOGIC =========

    def on_new_bar(self):
        need = max(self.cfg.ScanBars + self.cfg.MaxR + 5, 300)
        rates = mt5.copy_rates_from_pos(self.cfg.symbol, self.cfg.timeframe, 0, need)
        if rates is None or len(rates) < (self.cfg.MaxR + 5):
            return

        df = pd.DataFrame(rates)
        # df columns: time, open, high, low, close, tick_volume, spread, real_volume

        last_time = datetime.fromtimestamp(df["time"].iloc[-1])
        if self.last_bar_time is not None and last_time == self.last_bar_time:
            return
        self.last_bar_time = last_time

        # Indicators
        df["ma3"] = df["close"].rolling(self.cfg.InpMAPerFast).mean()
        df["ma20"] = df["close"].rolling(self.cfg.InpMAPerMid).mean()
        df["ma150"] = df["close"].rolling(self.cfg.InpMAPerSlow).mean()
        df["atr"] = self.compute_atr(df, self.cfg.AtrPeriod)

        if self.cfg.UseADXFilter:
            df["adx"] = self.compute_adx(df, self.cfg.ADXPeriod)
        else:
            df["adx"] = np.nan

        if len(df) < max(self.cfg.InpMAPerSlow, self.cfg.AtrPeriod, self.cfg.ADXPeriod) + 5:
            return

        ma3_0, ma3_1, ma3_2 = df["ma3"].iloc[-1], df["ma3"].iloc[-2], df["ma3"].iloc[-3]
        ma20_0, ma20_1, ma20_2 = df["ma20"].iloc[-1], df["ma20"].iloc[-2], df["ma20"].iloc[-3]
        ma150_0 = df["ma150"].iloc[-1]

        close_0, close_1 = df["close"].iloc[-1], df["close"].iloc[-2]
        high_0, high_1 = df["high"].iloc[-1], df["high"].iloc[-2]
        low_0, low_1 = df["low"].iloc[-1], df["low"].iloc[-2]
        time_1 = datetime.fromtimestamp(df["time"].iloc[-2])

        cross_up_1 = (ma3_2 <= ma20_2) and (ma3_1 > ma20_1)
        cross_dn_1 = (ma3_2 >= ma20_2) and (ma3_1 < ma20_1)

        if cross_up_1:
            self.last_up_time = time_1
        if cross_dn_1:
            self.last_dn_time = time_1

        bear_state_1 = ma3_1 < ma20_1
        bull_state_1 = ma3_1 > ma20_1

        aligned_long = (ma3_0 > ma20_0) and (ma20_0 > ma150_0)
        aligned_short = (ma3_0 < ma20_0) and (ma20_0 < ma150_0)

        price_ok_long = (not self.cfg.RequireVs150) or (close_0 > ma150_0)
        price_ok_short = (not self.cfg.RequireVs150) or (close_0 < ma150_0)

        strict_long_ok = (
            self.last_up_time is not None
            and self.last_dn_time is not None
            and self.last_up_time > self.last_dn_time
        )
        strict_short_ok = (
            self.last_up_time is not None
            and self.last_dn_time is not None
            and self.last_dn_time > self.last_up_time
        )

        long_cross_ok = strict_long_ok if self.cfg.UseStrictSeq else cross_up_1
        short_cross_ok = strict_short_ok if self.cfg.UseStrictSeq else cross_dn_1

        adx_ok = True
        if self.cfg.UseADXFilter:
            adx_val = df["adx"].iloc[-1]
            if np.isnan(adx_val):
                return
            adx_ok = adx_val > self.cfg.ADXThreshold

        lastPH, phAgo, lastPL, plAgo = self.find_last_confirmed_pivots(df)
        if lastPH is None and lastPL is None:
            return

        break_long = False
        break_short = False

        if lastPH is not None:
            if self.cfg.UseCloseBreakout:
                break_long = (close_1 <= lastPH) and (close_0 > lastPH)
            else:
                break_long = (high_1 <= lastPH) and (high_0 > lastPH)

        if lastPL is not None:
            if self.cfg.UseCloseBreakout:
                break_short = (close_1 >= lastPL) and (close_0 < lastPL)
            else:
                break_short = (low_1 >= lastPL) and (low_0 < lastPL)

        gates_long = (
            self.cfg.AllowLong
            and aligned_long
            and price_ok_long
            and adx_ok
            and long_cross_ok
        )
        gates_short = (
            self.cfg.AllowShort
            and aligned_short
            and price_ok_short
            and adx_ok
            and short_cross_ok
        )

        tick = mt5.symbol_info_tick(self.cfg.symbol)
        ask = tick.ask
        bid = tick.bid

        # ===== EARLY EXIT =====
        if self.cfg.ExitOnOppCross and self.position_open_for_symbol():
            pos = self.get_own_position()
            if pos is not None:
                if pos.type == mt5.POSITION_TYPE_BUY:
                    if bear_state_1 and (close_1 < min(ma3_1, ma20_1)):
                        print(f"[EXIT LONG] 3<20 + close below MAs @ {time_1}")
                        self.close_open_position_if_any()
                elif pos.type == mt5.POSITION_TYPE_SELL:
                    if bull_state_1 and (close_1 > max(ma3_1, ma20_1)):
                        print(f"[EXIT SHORT] 3>20 + close above MAs @ {time_1}")
                        self.close_open_position_if_any()

        # ===== PENDING MODE =====
        if self.cfg.UsePendingStops:
            if self.pend_long_ticket is not None and cross_dn_1:
                if self.cancel_pending(self.pend_long_ticket):
                    self.pend_long_ticket = None
            if self.pend_short_ticket is not None and cross_up_1:
                if self.cancel_pending(self.pend_short_ticket):
                    self.pend_short_ticket = None

            if self.pend_long_ticket is not None:
                if not mt5.orders_get(ticket=self.pend_long_ticket):
                    self.pend_long_ticket = None
            if self.pend_short_ticket is not None:
                if not mt5.orders_get(ticket=self.pend_short_ticket):
                    self.pend_short_ticket = None

            if self.cfg.OnlyOnePos and self.position_open_for_symbol():
                return

            if (
                gates_long
                and self.pend_long_ticket is None
                and not self.position_open_for_symbol()
                and lastPL is not None
                and lastPH is not None
            ):
                entry = lastPH + self.cfg.EntryBufferPoints * self.point
                if entry <= ask:
                    entry = ask + self.cfg.EntryBufferPoints * self.point

                sl = lastPL - self.cfg.SLBufferPoints * self.point
                risk = entry - sl
                if risk > 0:
                    tp = entry + self.cfg.InpRmultipleTP * risk
                    ticket = self.place_pending_stop(True, entry, sl, tp)
                    if ticket is not None:
                        self.pend_long_ticket = ticket

            if (
                gates_short
                and self.pend_short_ticket is None
                and not self.position_open_for_symbol()
                and lastPL is not None
                and lastPH is not None
            ):
                entry = lastPL - self.cfg.EntryBufferPoints * self.point
                if entry >= bid:
                    entry = bid - self.cfg.EntryBufferPoints * self.point

                sl = lastPH + self.cfg.SLBufferPoints * self.point
                risk = sl - entry
                if risk > 0:
                    tp = entry - self.cfg.InpRmultipleTP * risk
                    ticket = self.place_pending_stop(False, entry, sl, tp)
                    if ticket is not None:
                        self.pend_short_ticket = ticket

            return

        # ===== MARKET MODE =====
        if self.cfg.OnlyOnePos and self.position_open_for_symbol():
            return

        if gates_long and break_long:
            if lastPL is None:
                return
            sl = lastPL - self.cfg.SLBufferPoints * self.point
            risk = ask - sl
            if risk <= 0:
                return
            tp = ask + self.cfg.InpRmultipleTP * risk
            lots = self.calc_lots_by_risk(sl_price=sl, entry_price=ask)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": self.cfg.symbol,
                "volume": lots,
                "type": mt5.ORDER_TYPE_BUY,
                "price": ask,
                "sl": sl,
                "tp": tp,
                "deviation": 20,
                "magic": self.cfg.Magic,
                "comment": "CP-LONG",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_RETURN,
            }
            res = mt5.order_send(req)
            print(f"[LONG] ret={res.retcode} lots={lots} sl={sl} tp={tp}")
            return

        if gates_short and break_short:
            if lastPH is None:
                return
            sl = lastPH + self.cfg.SLBufferPoints * self.point
            risk = sl - bid
            if risk <= 0:
                return
            tp = bid - self.cfg.InpRmultipleTP * risk
            lots = self.calc_lots_by_risk(sl_price=sl, entry_price=bid)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": self.cfg.symbol,
                "volume": lots,
                "type": mt5.ORDER_TYPE_SELL,
                "price": bid,
                "sl": sl,
                "tp": tp,
                "deviation": 20,
                "magic": self.cfg.Magic,
                "comment": "CP-SHORT",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_RETURN,
            }
            res = mt5.order_send(req)
            print(f"[SHORT] ret={res.retcode} lots={lots} sl={sl} tp={tp}")
            return
