package handlers

import (
	"sort"
	"strconv"
	"strings"

	"github.com/bytedance/sonic"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/maximhq/bifrost/transports/v2/bifrost-http/lib"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
	"github.com/valyala/fasthttp"
)

type ListModelsView struct {
	providers map[string]bool
}

func NewListModelsView(providers []schemas.ModelProvider) *ListModelsView {
	set := make(map[string]bool, len(providers))
	for _, provider := range providers {
		set[string(provider)] = true
	}
	return &ListModelsView{providers: set}
}

func (v *ListModelsView) BareID(id string) string {
	prefix, rest, found := strings.Cut(id, "/")
	if !found || rest == "" || !v.providers[prefix] {
		return id
	}
	return rest
}

func (v *ListModelsView) Flatten(resp *schemas.BifrostListModelsResponse) {
	if resp == nil {
		return
	}
	seen := make(map[string]bool, len(resp.Data))
	models := resp.Data[:0]
	for _, model := range resp.Data {
		model.ID = v.BareID(model.ID)
		if seen[model.ID] {
			continue
		}
		seen[model.ID] = true
		models = append(models, model)
	}
	resp.Data = models
}

func (v *ListModelsView) Encode(resp *schemas.BifrostListModelsResponse) ([]byte, error) {
	body, err := sonic.ConfigStd.Marshal(resp)
	if err != nil || resp == nil {
		return body, err
	}
	for i, model := range resp.Data {
		if len(model.ProviderFields) == 0 {
			continue
		}
		keys := make([]string, 0, len(model.ProviderFields))
		for key := range model.ProviderFields {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		prefix := "data." + strconv.Itoa(i) + "."
		for _, key := range keys {
			path := prefix + v.EscapePath(key)
			if gjson.GetBytes(body, path).Exists() {
				continue
			}
			body, err = sjson.SetRawBytes(body, path, model.ProviderFields[key])
			if err != nil {
				return nil, err
			}
		}
	}
	return body, nil
}

func (v *ListModelsView) EscapePath(key string) string {
	var b strings.Builder
	for _, r := range key {
		switch r {
		case '.', '*', '?', '|', '#', '@', '\\', '!', '=', '<', '>', '%', ':':
			b.WriteByte('\\')
		}
		b.WriteRune(r)
	}
	return b.String()
}

func (v *ListModelsView) Send(ctx *fasthttp.RequestCtx, resp *schemas.BifrostListModelsResponse) {
	v.Flatten(resp)
	body, err := v.Encode(resp)
	if err != nil {
		SendError(ctx, fasthttp.StatusInternalServerError, "Failed to encode response: "+err.Error())
		return
	}
	ctx.SetContentType("application/json")
	body = lib.StripExtraFieldsIfInHeaders(ctx, body)
	ctx.SetBody(append(body, '\n'))
}
