package handlers

import (
	"encoding/json"
	"testing"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func newTestListModelsView() *ListModelsView {
	return NewListModelsView([]schemas.ModelProvider{"image-gen", "tts", "vllm", "qwen-image"})
}

func TestListModelsViewStripsKnownProviderPrefix(t *testing.T) {
	view := newTestListModelsView()
	require.Equal(t, "v2", view.BareID("image-gen/v2"))
	require.Equal(t, "Qwen/Qwen-Image-2.1-Turbo", view.BareID("qwen-image/Qwen/Qwen-Image-2.1-Turbo"))
	require.Equal(t, "zai-org/GLM-5.2", view.BareID("zai-org/GLM-5.2"))
	require.Equal(t, "local-llm", view.BareID("local-llm"))
}

func TestListModelsViewFlattenDeduplicates(t *testing.T) {
	resp := &schemas.BifrostListModelsResponse{Data: []schemas.Model{
		{ID: "tts/local-tts"},
		{ID: "vllm/local-llm"},
		{ID: "image-gen/local-llm"},
	}}
	newTestListModelsView().Flatten(resp)
	ids := make([]string, 0, len(resp.Data))
	for _, model := range resp.Data {
		ids = append(ids, model.ID)
	}
	require.Equal(t, []string{"local-tts", "local-llm"}, ids)
}

func TestListModelsViewEncodeInlinesProviderFields(t *testing.T) {
	resp := &schemas.BifrostListModelsResponse{Data: []schemas.Model{
		{
			ID:      "image-gen/v2",
			OwnedBy: schemas.Ptr("tnd-ai"),
			ProviderFields: map[string]json.RawMessage{
				"sizes":                json.RawMessage(`["1024x1024","1280x720"]`),
				"max_reference_images": json.RawMessage(`2`),
				"owned_by":             json.RawMessage(`"upstream"`),
				"a.b":                  json.RawMessage(`1`),
			},
		},
		{ID: "vllm/local-llm"},
	}}
	view := newTestListModelsView()
	view.Flatten(resp)
	body, err := view.Encode(resp)
	require.NoError(t, err)
	require.Equal(t, "v2", gjson.GetBytes(body, "data.0.id").String())
	require.JSONEq(t, `["1024x1024","1280x720"]`, gjson.GetBytes(body, "data.0.sizes").Raw)
	require.Equal(t, int64(2), gjson.GetBytes(body, "data.0.max_reference_images").Int())
	require.Equal(t, "tnd-ai", gjson.GetBytes(body, "data.0.owned_by").String())
	require.Equal(t, int64(1), gjson.GetBytes(body, `data.0.a\.b`).Int())
	require.Equal(t, "local-llm", gjson.GetBytes(body, "data.1.id").String())
	require.False(t, gjson.GetBytes(body, "data.1.sizes").Exists())
}
