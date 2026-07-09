import threading

from hydra.utils import instantiate


class AggregationApp:
    def __init__(
        self,
        displayer,
        subscriber,
        max_wall_seconds=None,
    ):
        self.displayer = instantiate(displayer)
        print("Displayer Setup Done")
        self.subscriber = instantiate(subscriber, displayer=self.displayer)
        print("Subscriber Setup Done")

        self.max_wall_seconds = max_wall_seconds

    def run(self):
        self.subscriber.start()

        if self.max_wall_seconds is not None and self.max_wall_seconds > 0:
            threading.Timer(
                self.max_wall_seconds,
                self.displayer.request_stop,
            ).start()
            print(f"Will stop after {self.max_wall_seconds} s (wall clock)")

        try:
            self.displayer.run_loop()
        finally:
            self.subscriber.stop()
            self.displayer.request_stop()
