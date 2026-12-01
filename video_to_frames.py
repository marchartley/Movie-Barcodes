import argparse
from pathlib import Path

import cv2
import os
import os.path
import pickle
import numpy as np

def get_frames_from_video(path: Path, skip: int = 10, max_frames: int = -1) -> np.ndarray:
	frames = []
	video = cv2.VideoCapture(path)
	frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
	i = 0

	while max_frames == -1 or i < max_frames:
		if not video.grab():
			break

		i += 1

		if i % skip == 0:
			success, frame = video.retrieve()

			if success:
				frames.append(frame)

	video.release()
	return np.array(frames)

def get_mean_frames_from_video(path: Path, skip: int = 10, max_frames: int = -1) -> np.ndarray:
	frames = []
	video = cv2.VideoCapture(path)
	frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
	i = 0

	while max_frames == -1 or i < max_frames:
		if not video.grab():
			break

		i += 1

		if i % skip == 0:
			success, frame = video.retrieve()

			if success:
				frames.append(get_mean_color_of_frame(frame))

	video.release()
	return np.array(frames) * 255.0

def get_mean_color_of_frame(frame) -> np.ndarray:
	if isinstance(frame, Path) and os.path.exists(frame):
		frame = cv2.imread(frame)
	return np.array(cv2.mean(frame)[:3]) / 255.0


def save_frame_colors(video_path: Path, path_to_save: Path) -> None:
	if os.path.exists(video_path):
		video = get_frames_from_video(video_path)
	else:
		raise FileNotFoundError(f"Did not find video file '{video_path}'")

	colors = []
	for i, frame in enumerate(video):
		colors.append(get_mean_color_of_frame(frame))

	pickle.dump(colors, open(path_to_save, 'wb+'))

def create_image_of_mean_colors(video_path: Path,
                                path_to_save: Path,
                                display: bool = True,
                                save_every: int = 10,
                                max_frames: int = 5000) -> None:
	img_height = 100
	if os.path.exists(video_path):
		video = get_mean_frames_from_video(video_path, skip = save_every, max_frames = max_frames)
	else:
		raise FileNotFoundError(f"Did not find video file '{video_path}'")

	image = np.zeros((img_height, len(video), 3), dtype=np.uint8)
	for i, color in enumerate(video):
		image[:, i] = color

	cv2.imwrite(path_to_save, image)

	if display:
		cv2.imshow('image', image)
		cv2.waitKey(0)
		cv2.destroyAllWindows()


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--save_every', type=int, default=60)
	parser.add_argument('--max_frames', type=int, default=-1)
	parser.add_argument('--display', action='store_true')
	parser.add_argument('video_path', type=Path)
	parser.add_argument('output', type=Path)
	args = parser.parse_args()

	video_path = args.video_path
	output_path = args.output
	display = args.display
	save_every = args.save_every
	max_frames = args.max_frames

	create_image_of_mean_colors(video_path, output_path, display=display, save_every=save_every, max_frames=max_frames)
	print(f"Saved images to '{output_path}'")
