from typing import List, Dict, Tuple


class HoldValidationError(Exception):
    pass


class HoldValidator:
    @staticmethod
    def validate_event_map_holds(event_map: Dict[float, str]) -> Tuple[bool, List[str]]:
        errors = []
        active_holds: Dict[int, float] = {}  # lane -> start_beat

        sorted_beats = sorted(event_map.keys())

        for b in sorted_beats:
            row = event_map[b]
            if len(row) != 5:
                errors.append(f"Beat {b}: Dòng không đúng 5 lane ('{row}')")
                continue

            for lane, ch in enumerate(row):
                if ch == '2':  # Head
                    if lane in active_holds:
                        errors.append(f"Beat {b}: Hold head tại lane {lane} bị trùng (lane đã active từ beat {active_holds[lane]}).")
                    else:
                        active_holds[lane] = b
                elif ch == '3':  # Tail
                    if lane not in active_holds:
                        errors.append(f"Beat {b}: Orphan hold tail tại lane {lane} (không có head trước đó).")
                    else:
                        head_b = active_holds[lane]
                        if b <= head_b:
                            errors.append(f"Beat {b}: Hold tail xảy ra tại/trước head beat ({head_b}).")
                        del active_holds[lane]

        if active_holds:
            for lane, head_b in active_holds.items():
                errors.append(f"Lane {lane} có hold head tại beat {head_b} chưa được đóng khi kết thúc chart.")

        return len(errors) == 0, errors