package openai

import (
	"testing"

	"github.com/bytedance/sonic"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/require"
)

func TestImageStreamProgressIsLifecycleEvent(t *testing.T) {
	jsonData := `{"type":"image_generation.progress","stage":"drawing","progress":10,"message":"Đang vẽ ảnh 1/1"}`
	var response OpenAIImageStreamResponse
	require.NoError(t, sonic.UnmarshalString(jsonData, &response))
	require.True(t, response.IsLifecycleEvent())

	chunk := NewImageStreamLifecycleChunk(&response, jsonData)
	body, err := (schemas.BifrostStreamChunk{BifrostImageGenerationStreamResponse: chunk}).MarshalJSON()
	require.NoError(t, err)
	var decoded map[string]interface{}
	require.NoError(t, sonic.Unmarshal(body, &decoded))
	require.Equal(t, "image_generation.progress", decoded["type"])
	require.Equal(t, "drawing", decoded["stage"])
	require.Equal(t, float64(10), decoded["progress"])
	require.Equal(t, "Đang vẽ ảnh 1/1", decoded["message"])
	require.Contains(t, decoded, "extra_fields")
}

func TestImageStreamStandardEventsAreNotLifecycle(t *testing.T) {
	for _, eventType := range []schemas.ImageEventType{
		schemas.ImageGenerationEventTypePartial, schemas.ImageGenerationEventTypeCompleted,
		schemas.ImageEditEventTypePartial, schemas.ImageEditEventTypeCompleted, "error",
	} {
		response := OpenAIImageStreamResponse{Type: eventType}
		require.False(t, response.IsLifecycleEvent(), eventType)
	}
}

func TestImageStreamLiftsDataImages(t *testing.T) {
	var response OpenAIImageStreamResponse
	require.NoError(t, sonic.UnmarshalString(`{"type":"image_generation.completed","data":[{"b64_json":"Zmlyc3Q="},{"b64_json":"c2Vjb25k"}]}`, &response))

	extra := response.LiftDataImages()
	require.NotNil(t, response.B64JSON)
	require.Equal(t, "Zmlyc3Q=", *response.B64JSON)
	require.Equal(t, 0, *response.PartialImageIndex)
	require.Equal(t, []OpenAIImageStreamData{{B64JSON: "c2Vjb25k"}}, extra)
}

func TestImageStreamKeepsTopLevelImage(t *testing.T) {
	response := OpenAIImageStreamResponse{Type: schemas.ImageGenerationEventTypeCompleted, B64JSON: schemas.Ptr("dG9w")}
	require.Nil(t, response.LiftDataImages())
	require.Equal(t, "dG9w", *response.B64JSON)
	require.Nil(t, response.PartialImageIndex)
}
