package openai

import (
	"context"
	"encoding/json"

	"github.com/bytedance/sonic"
	providerUtils "github.com/maximhq/bifrost/core/providers/utils"
	"github.com/maximhq/bifrost/core/schemas"
)

type OpenAIImageStreamData struct {
	B64JSON       string `json:"b64_json,omitempty"`
	URL           string `json:"url,omitempty"`
	RevisedPrompt string `json:"revised_prompt,omitempty"`
}

func (r *OpenAIImageStreamResponse) IsLifecycleEvent() bool {
	switch r.Type {
	case "", "error",
		schemas.ImageGenerationEventTypePartial, schemas.ImageGenerationEventTypeCompleted,
		schemas.ImageEditEventTypePartial, schemas.ImageEditEventTypeCompleted:
		return false
	}
	return true
}

func (r *OpenAIImageStreamResponse) LiftDataImages() []OpenAIImageStreamData {
	if r.B64JSON != nil || len(r.Data) == 0 {
		return nil
	}
	first := r.Data[0]
	if first.B64JSON != "" {
		r.B64JSON = schemas.Ptr(first.B64JSON)
	}
	if r.PartialImageIndex == nil {
		r.PartialImageIndex = schemas.Ptr(0)
	}
	return r.Data[1:]
}

func NewImageStreamLifecycleChunk(response *OpenAIImageStreamResponse, jsonData string) *schemas.BifrostImageGenerationStreamResponse {
	var fields map[string]json.RawMessage
	if err := sonic.UnmarshalString(jsonData, &fields); err != nil {
		fields = nil
	}
	delete(fields, "type")
	return &schemas.BifrostImageGenerationStreamResponse{
		Type:           response.Type,
		ProviderFields: fields,
	}
}

func NewImageStreamDataChunk(eventType schemas.ImageEventType, index int, image OpenAIImageStreamData) *schemas.BifrostImageGenerationStreamResponse {
	return &schemas.BifrostImageGenerationStreamResponse{
		Type:          eventType,
		Index:         index,
		B64JSON:       image.B64JSON,
		URL:           image.URL,
		RevisedPrompt: image.RevisedPrompt,
	}
}

func SendImageStreamChunk(ctx *schemas.BifrostContext, postHookRunner schemas.PostHookRunner, responseChan chan *schemas.BifrostStreamChunk, postHookSpanFinalizer func(context.Context), chunk *schemas.BifrostImageGenerationStreamResponse) {
	providerUtils.ProcessAndSendResponse(ctx, postHookRunner,
		providerUtils.GetBifrostResponseForStreamResponse(nil, nil, nil, nil, nil, chunk),
		responseChan, postHookSpanFinalizer)
}

func SendImageStreamExtraImages(ctx *schemas.BifrostContext, postHookRunner schemas.PostHookRunner, responseChan chan *schemas.BifrostStreamChunk, postHookSpanFinalizer func(context.Context), eventType schemas.ImageEventType, images []OpenAIImageStreamData) {
	for i, image := range images {
		SendImageStreamChunk(ctx, postHookRunner, responseChan, postHookSpanFinalizer, NewImageStreamDataChunk(eventType, i+1, image))
	}
}
