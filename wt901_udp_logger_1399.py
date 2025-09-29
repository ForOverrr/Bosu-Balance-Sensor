#!/usr/bin/env python3
import socket, csv, os, datetime, argparse, sys

DEFAULT_PORT = 1399

HEADER = [
    "Receiving time",
    "AccelerationX","AccelerationY","AccelerationZ",
    "Angular VelocityX","Angular VelocityY","Angular VelocityZ",
    "AngleX","AngleY","AngleZ"
]

def now_iso():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

def open_csv(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if f.tell() == 0:
        w.writerow(HEADER)
    return f, w

def parse_wt901_line(line_bytes):
    s = line_bytes.strip().decode("utf-8", errors="ignore")
    if not s:
        return None
    low = s.lower()
    if ("accelerationx" in low and "anglex" in low) or low.startswith("receiving time"):
        return "HEADER"
    parts = [p.strip() for p in s.replace("\t", ",").split(",")]
    def is_float(x):
        try:
            float(x); return True
        except Exception:
            return False
    if len(parts) >= 10 and not is_float(parts[0]) and is_float(parts[1]):
        return parts[:10]
    nums = [p for p in parts if is_float(p)]
    if len(nums) >= 9:
        return [now_iso()] + nums[:9]
    kv = {}
    for p in parts:
        if ":" in p:
            k, v = p.split(":", 1)
            kv[k.strip().lower()] = v.strip()
    if kv:
        alias = {
            "accelerationx":"AccelerationX","accelerationy":"AccelerationY","accelerationz":"AccelerationZ",
            "gx":"Angular VelocityX","gy":"Angular VelocityY","gz":"Angular VelocityZ",
            "angular velocityx":"Angular VelocityX","angular velocityy":"Angular VelocityY","angular velocityz":"Angular VelocityZ",
            "anglex":"AngleX","angley":"AngleY","anglez":"AngleZ",
        }
        row = [now_iso()]
        for h in HEADER[1:]:
            key = h.lower()
            v = kv.get(key, None)
            if v is None:
                for k_alias, h_name in alias.items():
                    if h_name.lower() == key and k_alias in kv:
                        v = kv[k_alias]; break
            if v is None:
                return None
            row.append(v)
        return row
    return None

def run_udp(port, out_path, bind_ip="0.0.0.0"):
    print(f"✅ WT901 UDP logger started. Listening on {bind_ip}:{port}")
    print(f"💾 Writing to: {out_path}")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((bind_ip, port))
    f, w = open_csv(out_path)
    dropped = 0
    shown = 0
    try:
        while True:
            data, addr = sock.recvfrom(4096)
            row = parse_wt901_line(data)
            if row == "HEADER":
                continue
            if not row:
                dropped += 1
                if dropped % 50 == 0:
                    print(f"[warn] Dropped {dropped} unparsable lines")
                continue
            w.writerow(row)
            f.flush()
            if shown < 5:
                print(f"From {addr}  Angles(deg)=({row[7]}, {row[8]}, {row[9]})  Gyro(dps)=({row[4]}, {row[5]}, {row[6]})  Acc(g)=({row[1]}, {row[2]}, {row[3]})")
                shown += 1
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user.")
    finally:
        f.close()

def main():
    ap = argparse.ArgumentParser(description="WT901 UDP logger (same port/connection as your setup)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"UDP port to listen on (default {DEFAULT_PORT})")
    ap.add_argument("--out", default="logs/wt901_udp_1399.csv", help="Output CSV path")
    ap.add_argument("--bind", default="0.0.0.0", help="Bind IP (default 0.0.0.0)")
    args = ap.parse_args()
    try:
        run_udp(args.port, args.out, args.bind)
    except OSError as e:
        print(f"❌ Could not bind to {args.bind}:{args.port}. Is the WitMotion app still open or is the port blocked?\n{e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
