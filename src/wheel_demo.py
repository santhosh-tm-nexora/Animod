"""Render an original 20-second explainer with a procedural 3D wheel."""

import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SIZE = (540, 960)
FPS = 30
SHOTS = (
    (58, 0.78, "WHY DOES IT LOOK", "LIKE IT'S GOING BACKWARD?"),
    (22, 1.05, "A CAMERA SAMPLES", "ONE IMAGE PER FRAME"),
    (-18, 1.02, "THE NEXT SPOKE", "APPEARS JUST BEHIND"),
    (-52, 0.78, "THE WHEEL STILL", "SPINS FORWARD"),
)


def spin(vertices, angle):
    c, s = math.cos(angle), math.sin(angle)
    return vertices @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def wheel():
    faces = []
    for index in range(64):
        angles = np.arange(index, index + 2) * math.tau / 64

        def edge(radius, depth):
            return np.column_stack((radius * np.cos(angles), radius * np.sin(angles), [depth] * 2))

        front, rear = edge(1.7, .32), edge(1.7, -.32)
        inner, back_inner = edge(1.28, .32), edge(1.28, -.32)
        tread = (33, 49, 58) if index % 4 else (54, 75, 83)
        faces.extend([
            (np.vstack((front, rear[::-1])), tread),
            (np.vstack((front, inner[::-1])), (26, 46, 57)),
            (np.vstack((rear, back_inner[::-1])), (26, 46, 57)),
            (np.vstack((inner, back_inner[::-1])), (17, 28, 40)),
            (np.vstack((edge(.32, .37), [[0, 0, .37]])), (208, 230, 233)),
        ])
    for index in range(8):
        spoke = np.array([[.2, -.095, .2], [1.34, -.13, .2], [1.34, .13, .2], [.2, .095, .2]])
        rear = spoke - [0, 0, .4]
        shape = [spoke, rear, np.vstack((spoke[:2], rear[:2][::-1])),
                 np.vstack((spoke[2:], rear[2:][::-1]))]
        color = (255, 175, 63) if index == 0 else (65, 202, 215)
        for side, tint in zip(shape, (1, .8, .58, .68)):
            faces.append((spin(side, index * math.tau / 8), tuple(int(v * tint) for v in color)))
    return faces


def render(output: Path):
    width, height = SIZE
    output.parent.mkdir(parents=True, exist_ok=True)
    faces = wheel()
    vertices = np.concatenate([face for face, _ in faces])
    offsets = np.cumsum([0] + [len(face) for face, _ in faces])
    background = Image.new("RGB", SIZE)
    backdrop = ImageDraw.Draw(background)
    for y in range(height):
        glow = math.exp(-((y - 450) / 275) ** 2)
        backdrop.line((0, y, width, y), fill=(int(8 + 12 * glow), int(16 + 25 * glow), int(28 + 35 * glow)))
    font = ImageFont.truetype("arialbd.ttf", 32)
    small = ImageFont.truetype("arial.ttf", 17)
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-vf", "scale=1080:1920",
               "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for frame in range(20 * FPS):
            shot, frame_in_shot = divmod(frame, 5 * FPS)
            time = frame_in_shot / FPS
            yaw, scale, title, subtitle = SHOTS[shot]
            yaw = math.radians(yaw + 12 * math.sin(time * .55))
            # Eight spokes. Each simulated exposure advances seven eighths of one spoke.
            exposure = math.floor(time * 4)
            angle = -exposure * math.tau * 7 / 64 if shot in (1, 2) else -time * 3.5
            points = spin(vertices, angle)
            c, s = math.cos(yaw), math.sin(yaw)
            x, y, z = (points @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T).T
            perspective = 550 * scale / (4.4 - z)
            projected = np.column_stack((width / 2 + perspective * x, 470 - perspective * y))
            image = background.copy()
            draw = ImageDraw.Draw(image)
            draw.ellipse((118, 705, 422, 736), fill=(7, 16, 26))
            depths = np.add.reduceat(z, offsets[:-1]) / np.diff(offsets)
            for i in np.argsort(depths):
                draw.polygon(list(map(tuple, projected[offsets[i]:offsets[i + 1]])), fill=faces[i][1])
            highlight = (255, 180, 69)
            draw.text((270, 116), title, font=font, fill=(238, 249, 252), anchor="mm")
            draw.text((270, 157), subtitle, font=font, fill=highlight, anchor="mm")
            label = "CONTINUOUS MOTION" if shot in (0, 3) else f"SAMPLED FRAME  {exposure + 1:02d}"
            draw.text((270, 777), label, font=small, fill=(162, 206, 218), anchor="mm")
            draw.rounded_rectangle((95, 819, 445, 823), radius=2, fill=(37, 70, 86))
            draw.rounded_rectangle((95, 819, 95 + 350 * (frame + 1) / 600, 823), radius=2, fill=highlight)
            ffmpeg.stdin.write(image.tobytes())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("FFmpeg could not encode the wheel demo.")


if __name__ == "__main__":
    render(Path("runs/wheel_3d_20s/wheel_visual.mp4"))
