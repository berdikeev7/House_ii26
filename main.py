from fastapi import FastAPI
import uvicorn
from mysite.api.predict import predict_router


house_app = FastAPI()

house_app.include_router(predict_router)


if __name__ == '__main__':
    uvicorn.run(house_app, host="127.0.0.1", port=8009)