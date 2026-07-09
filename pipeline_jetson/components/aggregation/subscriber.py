from __future__ import annotations

import json
import threading
from collections import deque
from typing import Optional

import paho.mqtt.client as mqtt

from pipeline_jetson.components.aggregation.displayer import TimeSyncDisplayer


class Subscriber:
    def __init__(
        self,
        broker_host: str,
        broker_port: int,
        sub_topic: str,
        sync_freq: float,
        displayer: TimeSyncDisplayer,
    ):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.sub_topic = sub_topic
        self.sync_freq = sync_freq
        self.displayer = displayer
        self.buffer_num = displayer.tail_frame_num

        self.target_timestamp = None
        self.camera_ids: set[str] = set()

        self._lock = threading.Lock()
        self._buffers: dict[str, deque[dict]] = {}

        self._client: Optional[mqtt.Client] = None

    def _topic_to_camera_id(self, topic: str) -> str:
        parts = topic.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid topic: {topic}")
        return parts[1]

    def on_connect(self, client, userdata, flags, rc):
        print("[SUB] connected:", rc)

        if rc == 0:
            client.subscribe(self.sub_topic)
            print("[SUB] subscribed:", self.sub_topic)
        else:
            print("[SUB] connection failed")

    def on_message(self, client, userdata, msg):
        try:
            payload_text = msg.payload.decode("utf-8")
            data = json.loads(payload_text)
        except Exception as e:
            print("[SUB] failed to parse message:", e)
            return

        camera_id = self._topic_to_camera_id(msg.topic)
        with self._lock:
            buf = self._buffers.get(camera_id)
            if buf is None:
                buf = deque(maxlen=self.buffer_num)
                self._buffers[camera_id] = buf
                self.camera_ids.add(camera_id)
                self.target_timestamp = data["timestamp"]
                print(f"[SUB] {camera_id} Started at {data['timestamp']}")
            buf.append(data)
            if self.target_timestamp <= data["timestamp"]:
                filled = self.displayer.submit(
                    self.target_timestamp, camera_id, list(buf), self.camera_ids
                )
                if filled:
                    self.target_timestamp = data["timestamp"] + self.sync_freq
                    print(
                        f"[SUB] {camera_id} submitted at {self.target_timestamp} ({data['timestamp']}) and Sync Success"
                    )
                else:
                    print(
                        f"[SUB] {camera_id} submitted at {self.target_timestamp} ({data['timestamp']}) and Sync still waiting"
                    )

    def start(self):
        sub_client = mqtt.Client(client_id="local_test_subscriber")
        self._client = sub_client

        sub_client.on_connect = self.on_connect
        sub_client.on_message = self.on_message

        sub_client.connect(
            self.broker_host,
            self.broker_port,
            keepalive=60,
        )

        sub_client.loop_start()

    def stop(self) -> None:
        client = self._client
        if client is None:
            return
        client.loop_stop()
        client.disconnect()
