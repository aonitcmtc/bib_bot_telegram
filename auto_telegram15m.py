import asyncio
from datetime import datetime, timedelta
import time
import os
from dotenv import load_dotenv


load_dotenv()

def next_15min_mark() -> datetime:
    """คำนวณเวลา 15 นาทีถัดไป เช่น :00, :15, :30, :45"""
    now = datetime.now()
    # หาว่าตอนนี้อยู่ใน slot ไหน แล้วบวก 1
    minutes = (now.minute // 15 + 1) * 15
    next_time = now.replace(second=0, microsecond=0) + timedelta(minutes=minutes - now.minute)
    return next_time

async def run_once():
    """งานหลัก 1 รอบ — ดึงข้อมูล → plot → YOLO → ส่ง Telegram"""
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"\n{'='*50}")
    print(f"  🚀 รันรอบใหม่: {now_str}")
    print(f"{'='*50}")

    try:
        # ---- ย้ายโค้ดทั้งหมดมาไว้ตรงนี้ ----

        # 1. Fetch Data
        import requests, pandas as pd, mplfinance as mpf
        import matplotlib.pyplot as plt, os
        from ultralytics import YOLO

        symbol = 'PAXGUSDT'
        interval = '15m'
        limit = 200
        window_size = 60

        imglast_dir = 'latest_images'
        os.makedirs(imglast_dir, exist_ok=True)
        output_file = os.path.join(imglast_dir, f"latest_{symbol}_{interval}.jpg")

        print("📡 ดึงข้อมูลล่าสุด...")
        url = 'https://api.binance.com/api/v3/klines'
        params = {'symbol': symbol, 'interval': interval, 'limit': limit}
        data = requests.get(url, params=params, timeout=10).json()

        df = pd.DataFrame(data, columns=[
            'time','open','high','low','close','volume',
            'close_time','qav','num_trades',
            'taker_base_vol','taker_quote_vol','ignore'
        ])
        df['time'] = pd.to_datetime(df['time'], unit='ms')
        df.set_index('time', inplace=True)
        for col in ['open','high','low','close','volume']:
            df[col] = df[col].astype(float)

        # 2. Indicators
        df['EMA20'] = df['close'].ewm(span=20).mean()
        df['EMA50'] = df['close'].ewm(span=50).mean()
        low_min  = df['low'].rolling(14).min()
        high_max = df['high'].rolling(14).max()
        df['%K'] = 100 * (df['close'] - low_min) / (high_max - low_min)
        df['%D'] = df['%K'].rolling(3).mean()
        df = df.dropna()
        temp = df.iloc[-window_size:]

        # 3. Plot
        apds = [
            mpf.make_addplot(temp['EMA20'], width=0.7),
            mpf.make_addplot(temp['EMA50'], width=0.7),
            mpf.make_addplot(temp['%K'], panel=1, width=0.5),
            mpf.make_addplot(temp['%D'], panel=1, width=0.5),
        ]
        fig, axes = mpf.plot(
            temp, type='candle', style='charles',
            addplot=apds, panel_ratios=(3,1),
            returnfig=True, axisoff=True, volume=False
        )
        ax = axes[0]
        start = temp.index[0]
        end   = temp.index[-1]
        first = temp.iloc[0]
        last  = temp.iloc[-1]
        ax.text(
            0.01, 0.95,
            f"{symbol} {interval}  :  {start} → {end}  |  Ost:{first['open']:.2f} Ced:{last['close']:.2f}",
            transform=ax.transAxes, fontsize=7, verticalalignment='top'
        )
        fig.savefig(output_file, dpi=100, bbox_inches='tight')
        plt.close(fig)
        print(f"✅ สร้างภาพแล้ว: {output_file}")

        # 4. YOLO
        model = YOLO("runs/detect/train/weights/best.pt")
        results = model(output_file, conf=0.25)
        os.makedirs("yolo_img", exist_ok=True)
        result_image_path = "yolo_img/result.jpg"
        results[0].save(filename=result_image_path)

        CLASS_NAMES = model.names
        emoji_map = {
            'BUY': '🟢', 'LONG': '🟢',
            'SELL': '🔴', 'SHORT': '🔴',
        }

        detections = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            xyxy   = box.xyxy[0].tolist()
            label  = CLASS_NAMES.get(cls_id, str(cls_id))
            detections.append({'label': label, 'conf': conf, 'box': xyxy})
            print(f"  → Class: {cls_id} ({label}), Conf: {conf:.2f}")

        if detections:
            best = max(detections, key=lambda x: x['conf'])
            signal_label = best['label'].upper()
            signal_conf  = best['conf']
            signal_emoji = emoji_map.get(signal_label, '🟡')
        else:
            signal_label = 'NO SIGNAL'
            signal_conf  = 0.0
            signal_emoji = '⚪'

        print(f"  ⭐ Best: {signal_emoji} {signal_label} ({signal_conf*100:.1f}%)")

        # 5. Telegram
        await send_photo_with_signal(
            result_image_path, detections,
            symbol, interval, last, emoji_map,
            signal_emoji, signal_label, signal_conf
        )

    except Exception as e:
        print(f"[ERROR] run_once failed: {e}")
        # แจ้ง Telegram ว่า error (optional)
        await send_error_alert(str(e))


async def send_photo_with_signal(
    image_path, detections,
    symbol, interval, last,
    emoji_map, signal_emoji, signal_label, signal_conf
):
    import httpx
    from dotenv import load_dotenv
    load_dotenv()

    TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
    TELEGRAM_CHAT_ID   = os.getenv('TELEGRAM_CHAT_ID')

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] ไม่มี Telegram credentials")
        return

    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    if detections:
        sorted_dets = sorted(detections, key=lambda x: x['conf'], reverse=True)
        det_lines = "\n".join(
            f"  {emoji_map.get(d['label'].upper(), '🟡')} {d['label'].upper()}  "
            f"<b>{d['conf']*100:.1f}%</b>"
            for d in sorted_dets
        )
        caption = (
            f"📊 <b>{symbol} {interval}</b>\n"
            f"🕐 {now_str}\n\n"
            f"🎯 <b>Detection Results</b>\n"
            f"{det_lines}\n\n"
            f"⭐ Best: {signal_emoji} <b>{signal_label}</b>  "
            f"Conf: <b>{signal_conf*100:.1f}%</b>\n"
            f"💰 Price Close: <b>{last['close']:.2f}</b>"
        )
    else:
        caption = (
            f"📊 <b>{symbol} {interval}</b>\n"
            f"🕐 {now_str}\n\n"
            f"⚪ <b>No Pattern Detected</b>\n"
            f"💰 Price Close: <b>{last['close']:.2f}</b>"
        )

    send_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            with open(image_path, 'rb') as f:
                res = await client.post(
                    send_url,
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                    files={"photo": ("result.jpg", f, "image/jpeg")}
                )
        data = res.json()
        if data.get("ok"):
            print(f"[OK]  ส่ง Telegram สำเร็จ! ID: {data['result']['message_id']}")
        else:
            print(f"[FAIL] Telegram: {data.get('error_code')} — {data.get('description')}")
    except Exception as e:
        print(f"[FAIL] Telegram error: {e}")


async def send_error_alert(error_msg: str):
    """ส่งแจ้งเตือน error ไป Telegram"""
    import httpx
    from dotenv import load_dotenv
    load_dotenv()

    TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
    TELEGRAM_CHAT_ID   = os.getenv('TELEGRAM_CHAT_ID')

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return

    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    caption = (
        f"⚠️ <b>Bot Error</b>\n"
        f"🕐 {now_str}\n\n"
        f"<code>{error_msg[:200]}</code>"
    )
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(url, json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": caption,
                "parse_mode": "HTML"
            })
    except Exception:
        pass


# =========================
# MAIN LOOP
# =========================
async def main():
    import os
    print("🤖 YOLO Signal Bot เริ่มทำงาน")
    print(f"   ⏰ รันทุก 15 นาที ที่ :00 :15 :30 :45")
    print(f"   🛑 กด Ctrl+C เพื่อหยุด\n")

    # รันทันทีรอบแรกก่อนเลย (optional — ลบได้ถ้าไม่ต้องการ)
    await run_once()

    while True:
        next_run = next_15min_mark()
        wait_sec = (next_run - datetime.now()).total_seconds()

        print(f"\n⏳ รอถึง {next_run.strftime('%H:%M:%S')} "
              f"(อีก {int(wait_sec//60)} นาที {int(wait_sec%60)} วินาที)")

        await asyncio.sleep(wait_sec)
        await run_once()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n🛑 Bot หยุดทำงานแล้ว")


# **การทำงานของ loop:**
# 🤖 Bot เริ่ม
#   → รันรอบแรกทันที (immediate run)
#   → คำนวณ :00/:15/:30/:45 ถัดไป
#   → sleep จนถึงเวลานั้น
#   → run_once() → loop ต่อ