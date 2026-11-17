package aimc.nativepredicate;

import com.google.gson.*;
import com.mojang.serialization.*;
import java.io.*;
import java.lang.reflect.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.function.Predicate;

/** Data codecs only: no MinecraftServer, level, connection, or model is created.
 * Obfuscated symbols are the official mappings for the pinned 1.21.11 server:
 * cg=ItemPredicate, kf=DataComponentMap, kd=DataComponentGetter, kh=DataComponentType,
 * pc=VanillaRegistries, amv=Bootstrap, jf$a=HolderLookup.Provider, cq$d=Ints.
 */
public final class ItemPredicateBridge {
    static DynamicOps<JsonElement> ops;
    static Codec<Object> predicateCodec, typeCodec, identifierCodec;
    static Class<?> predicateClass, getterClass, typeClass;
    static JsonObject respond(JsonObject request) throws Exception {
        JsonObject result=new JsonObject(); Object predicate;
        if (request.has("identifier")) {
            var parsed=identifierCodec.parse(ops,request.get("identifier"));
            if (parsed.error().isPresent()) {
                result.addProperty("valid",false);result.addProperty("error",parsed.error().get().message());return result;
            }
            Object id=parsed.getOrThrow();
            result.addProperty("valid",true);result.add("identifier",identifierCodec.encodeStart(ops,id).getOrThrow());
            return result;
        }
        var parsed=predicateCodec.parse(ops,request.get("predicate"));
        if (parsed.error().isPresent()) {
            result.addProperty("valid",false);result.addProperty("error",parsed.error().get().message());return result;
        }
        predicate=parsed.getOrThrow();
        result.addProperty("valid",true);
        result.add("normalized",predicateCodec.encodeStart(ops,predicate).getOrThrow());
        if (!request.has("components")) return result;
        boolean complete=request.has("components_complete") && request.get("components_complete").getAsBoolean();
        Set<String> known=new HashSet<>(),unknown=new HashSet<>();
        if (request.has("known_components")) for(var value:request.getAsJsonArray("known_components")) known.add(value.getAsString());
        if (request.has("unknown_components")) for(var value:request.getAsJsonArray("unknown_components")) unknown.add(value.getAsString());
        request.getAsJsonObject("components").keySet().forEach(known::add);
        Set<String> missing=new HashSet<>();
        Map<Object,Object> decoded=new HashMap<>();
        Object access=Proxy.newProxyInstance(ItemPredicateBridge.class.getClassLoader(),new Class<?>[]{getterClass},(proxy,method,args)->{
            if (method.isDefault()) return InvocationHandler.invokeDefault(proxy,method,args);
            if (args!=null && args.length==1 && typeClass.isInstance(args[0])) {
                String name=typeCodec.encodeStart(ops,args[0]).getOrThrow().getAsString();
                if (unknown.contains(name) || !complete && !known.contains(name)) { missing.add(name);return null; }
                if (!request.getAsJsonObject("components").has(name)) return null;
                if (!decoded.containsKey(args[0])) {
                    @SuppressWarnings("unchecked") Codec<Object> codec=(Codec<Object>)typeClass.getMethod("c").invoke(args[0]);
                    var value=codec.parse(ops,request.getAsJsonObject("components").get(name));
                    if (value.error().isPresent() && value.error().get().message().contains("Missing tag:")) {
                        missing.add(name);return null; // The connected registry is not bound in this lookup.
                    }
                    decoded.put(args[0],value.getOrThrow());
                }
                return decoded.get(args[0]);
            }
            throw new IllegalArgumentException("Unexpected native getter operation: "+method);
        });
        Object bounds=predicateClass.getMethod("b").invoke(predicate);
        boolean count=(boolean)Class.forName("cq$d").getMethod("d",int.class).invoke(bounds,request.get("count").getAsInt());
        @SuppressWarnings("unchecked") Predicate<Object> matcher=(Predicate<Object>)predicateClass.getMethod("c").invoke(predicate);
        boolean matched=count && matcher.test(access);
        if (missing.isEmpty()) result.addProperty("matches",matched); else result.add("matches",JsonNull.INSTANCE);
        JsonArray absent=new JsonArray();missing.stream().sorted().forEach(absent::add);result.add("unknown_reads",absent);
        return result;
    }
    @SuppressWarnings("unchecked")
    public static void main(String[] args) throws Exception {
        PrintStream output=new PrintStream(new FileOutputStream(FileDescriptor.out),true,StandardCharsets.UTF_8);
        System.setOut(System.err);
        Class.forName("w").getMethod("a").invoke(null);
        Class.forName("amv").getMethod("a").invoke(null);
        Object lookup=Class.forName("pc").getMethod("a").invoke(null);
        ops=(DynamicOps<JsonElement>)Class.forName("jf$a").getMethod("a",DynamicOps.class).invoke(lookup,JsonOps.INSTANCE);
        predicateClass=Class.forName("cg");getterClass=Class.forName("kd");typeClass=Class.forName("kh");
        predicateCodec=(Codec<Object>)predicateClass.getField("a").get(null);
        typeCodec=(Codec<Object>)typeClass.getField("a").get(null);
        identifierCodec=(Codec<Object>)Class.forName("amo").getField("a").get(null);
        output.println("{\"ready\":true,\"minecraft_version\":\"1.21.11\"}");
        BufferedReader input=new BufferedReader(new InputStreamReader(System.in,StandardCharsets.UTF_8));
        for(String line;(line=input.readLine())!=null;) {
            output.println(respond(JsonParser.parseString(line).getAsJsonObject()));
        }
    }
}
